#include "CornerPhase.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace vc::snap {
namespace {

constexpr int kRadius = 44;
constexpr int kDepth = 2 * kRadius + 1;
constexpr int kPad = 16;
constexpr int kBins = kDepth + 2 * kPad;

template<class T>
T square(T x) { return x * x; }

// Profiles are contiguous rows, each with kDepth entries. Each separable
// pass uses replicated boundaries and rounds back to the input precision.
void blurAxis(const cv::Mat1f& src, cv::Mat1f& dst, int length, int stride, double sigma)
{
    const int radius = static_cast<int>(4 * sigma + 0.5);
    std::vector<double> kernel(radius + 1);
    double norm = 0;
    for (int d = 0; d <= radius; ++d) {
        kernel[d] = std::exp(-0.5 * square(d / sigma));
        norm += (d == 0 ? 1 : 2) * kernel[d];
    }
    for (auto& v : kernel) v /= norm;

    dst.create(src.size());
    const float* in = src[0];
    float* out = dst[0];
    // Replicate endpoints once per line, then process contiguous lanes
    // of the same kernel tap without changing the order of summation.
    std::vector<double> padded(length + 2 * radius), sum(length);
    double* line = padded.data() + radius;
    for (int base = 0; base < src.rows * src.cols; base += length * stride) {
        for (int lane = 0; lane < stride; ++lane) {
            for (int i = 0; i < length; ++i)
                line[i] = in[base + lane + i * stride];
            std::fill_n(line - radius, radius, line[0]);
            std::fill_n(line + length, radius, line[length - 1]);
            for (int i = 0; i < length; ++i)
                sum[i] = kernel[0] * line[i];
            for (int d = 1; d <= radius; ++d)
                for (int i = 0; i < length; ++i)
                    sum[i] += kernel[d] * (line[i - d] + line[i + d]);
            for (int i = 0; i < length; ++i)
                out[base + lane + i * stride] = static_cast<float>(sum[i]);
        }
    }
}

cv::Mat1f smooth(const cv::Mat1f& src, int rows, int cols, double lateral, double depth)
{
    cv::Mat1f a, b;
    blurAxis(src, a, rows, cols * kDepth, lateral);
    blurAxis(a, b, cols, kDepth, lateral);
    if (depth == 0) return b;
    blurAxis(b, a, kDepth, 1, depth);
    return a;
}

struct Signal {
    cv::Mat2f value;
    cv::Mat1f frequency, energy;
};

Signal analyticSignal(const cv::Mat1f& profiles, int rows, int cols)
{
    // A one-sided difference of Gaussians yields a complex analytic
    // signal. Multiplication by i*k differentiates it in normal depth.
    std::array<float, kBins> gain{}, frequency{};
    for (int i = 1; i <= kBins / 2; ++i) {
        const float k = 2 * std::numbers::pi_v<float> * (float(i) / kBins);
        gain[i] = 2 * (std::exp(-0.5f * square(1.6f * k)) - std::exp(-0.5f * square(8.f * k)));
        frequency[i] = k;
    }
    const auto src = smooth(profiles, rows, cols, 0.7, 0);
    Signal s{cv::Mat2f(src.size()), cv::Mat1f(src.size()), cv::Mat1f(src.size())};
    cv::Mat1f padded(cols, kBins), derivative(src.size());
    cv::Mat2f spectrum, value, gradient;
    for (int row = 0; row < rows; ++row) {
        for (int c = 0; c < cols; ++c) {
            for (int k = 0; k < kBins; ++k) {
                const int d = std::abs(k - kPad);
                padded(c, k) = src(row * cols + c, d < kDepth ? d : 2 * (kDepth - 1) - d);
            }
        }
        cv::dft(padded, spectrum, cv::DFT_ROWS | cv::DFT_COMPLEX_OUTPUT);
        for (int c = 0; c < cols; ++c)
            for (int k = 0; k < kBins; ++k)
                spectrum(c, k) *= gain[k];
        constexpr int inverse = cv::DFT_ROWS | cv::DFT_INVERSE | cv::DFT_SCALE;
        cv::dft(spectrum, value, inverse);
        for (int c = 0; c < cols; ++c) {
            for (int k = 0; k < kBins; ++k) {
                const auto v = spectrum(c, k);
                spectrum(c, k) = cv::Vec2f(-v[1], v[0]) * frequency[k];
            }
        }
        cv::dft(spectrum, gradient, inverse);
        for (int c = 0; c < cols; ++c) {
            const int p = row * cols + c;
            for (int d = 0; d < kDepth; ++d) {
                const auto u = value(c, d + kPad);
                const auto du = gradient(c, d + kPad);
                s.value(p, d) = u;
                s.energy(p, d) = u.dot(u);
                derivative(p, d) = u[0] * du[1] - u[1] * du[0];
            }
        }
    }
    cv::Mat1f power;
    blurAxis(s.energy, power, kDepth, 1, 2.);
    blurAxis(derivative, s.frequency, kDepth, 1, 2.);
    for (int p = 0; p < src.rows; ++p)
        for (int d = 0; d < kDepth; ++d)
            s.frequency(p, d) = std::clamp(s.frequency(p, d) / (power(p, d) + 1e-8f), 0.115f, 0.9f);
    return s;
}

struct Edge {
    int a, b;
    std::array<float, kDepth> shift, mass;
    float slope, confidence;
};

std::vector<Edge> measureEdges(const Signal& s, int rows, int cols)
{
    std::vector<Edge> edges;
    edges.reserve((rows - 1) * cols + rows * (cols - 1));
    for (int step : {cols, 1}) {
        const int h = rows - (step == cols), w = cols - (step == 1);
        cv::Mat1f re(h*w, kDepth), im(h*w, kDepth), freq(h*w, kDepth), weight(h*w, kDepth);
        const auto start = edges.size();
        for (int i = 0; i < h*w; ++i) {
            const int a = (i / w) * cols + i % w, b = a + step;
            auto& e = edges.emplace_back();
            e.a = a;
            e.b = b;
            for (int d = 0; d < kDepth; ++d) {
                const auto u = s.value(a, d), v = s.value(b, d);
                re(i, d) = u.dot(v);
                im(i, d) = u[1] * v[0] - u[0] * v[1];
                weight(i, d) = std::min(s.energy(a, d), s.energy(b, d));
                freq(i, d) = weight(i, d) * (0.5f * (s.frequency(a, d) + s.frequency(b, d)));
            }
        }
        for (auto* field : {&re, &im, &freq, &weight})
            *field = smooth(*field, h, w, 1., 1.35);
        for (int i = 0; i < h*w; ++i) {
            auto& e = edges[start + i];
            for (int d = 0; d < kDepth; ++d) {
                const float phase = std::atan2(im(i, d), re(i, d));
                const float omega = freq(i, d) / (weight(i, d) + 1e-9f);
                e.mass[d] = weight(i, d) / (weight(i, d) + 0.015f);
                e.shift[d] = e.mass[d] * std::clamp(phase / (omega + 1e-6f), -3.4f, 3.4f);
            }
        }
    }
    return edges;
}

// An explicit orthonormal DCT-II also covers odd grid sizes.
cv::Mat1d cosineBasis(int n)
{
    cv::Mat1d basis(n, n);
    for (int k = 0; k < n; ++k) {
        const double scale = std::sqrt((k == 0 ? 1. : 2.) / n);
        for (int i = 0; i < n; ++i)
            basis(k, i) = scale * std::cos(std::numbers::pi * k * (i + 0.5) / n);
    }
    return basis;
}

// Solve (L + bend L^2 + screen I) h = rhs with a regular grid of locks.
// L is the grid Neumann Laplacian. The Schur correction enforces the locks
// and includes a constant mode when the unscreened operator is singular.
template<int Side>
class PinnedFit {
    static constexpr int pinCount = Side * Side;
    cv::Mat1d vertical_, horizontal_, inverse_, correction_;
    std::array<cv::Mat1d, pinCount> responses_;
    std::array<int, pinCount> pins_;
    double screen_;

    cv::Mat1d apply(const cv::Mat1d& rhs) const
    {
        cv::Mat1d x = vertical_ * rhs * horizontal_.t();
        cv::multiply(x, inverse_, x);
        return vertical_.t() * x * horizontal_;
    }

public:
    PinnedFit(int rows, int cols, double bend, double screen)
        : vertical_(cosineBasis(rows)), horizontal_(cosineBasis(cols)), inverse_(rows, cols), screen_(screen)
    {
        for (int r = 0; r < Side; ++r)
            for (int c = 0; c < Side; ++c)
                pins_[r * Side + c] = (r * (rows - 1) / (Side - 1)) * cols + c * (cols - 1) / (Side - 1);

        auto eigen = [](int i, int n) { return 4 * square(std::sin(std::numbers::pi * i / (2 * n))); };
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const double l = eigen(r, rows) + eigen(c, cols);
                const double denominator = l + bend * l * l + screen;
                inverse_(r, c) = denominator == 0 ? 0 : 1 / denominator;
            }
        }
        const int size = pinCount + (screen == 0);
        cv::Mat1d system(size, size, 0.);
        for (int i = 0; i < pinCount; ++i) {
            cv::Mat1d impulse(rows, cols, 0.);
            impulse(pins_[i]) = 1;
            responses_[i] = apply(impulse);
            for (int j = 0; j < pinCount; ++j)
                system(j, i) = responses_[i](pins_[j]);
            if (screen == 0) system(pinCount, i) = system(i, pinCount) = 1;
        }
        if (!cv::invert(system, correction_))
            throw std::runtime_error("Singular corner constraint system");
    }

    std::vector<float> solve(const std::vector<Edge>& edges, const std::vector<float>& target,
                             const std::vector<float>& previous) const
    {
        cv::Mat1d rhs(inverse_.size(), 0.);
        for (const auto& e : edges) {
            float shift = e.slope;
            if (!previous.empty()) {
                const float fitted = previous[e.b] - previous[e.a];
                const float error = shift - fitted;
                const float fraction = 0.065f + 0.935f * e.confidence / std::sqrt(1 + square(error / 0.4f));
                shift = fitted + fraction * error;
            }
            rhs(e.a) -= shift;
            rhs(e.b) += shift;
        }
        if (screen_ != 0)
            for (int p = 0; p < rhs.rows * rhs.cols; ++p)
                rhs(p) += static_cast<float>(screen_) * target[p];

        const auto base = apply(rhs);
        cv::Mat1d values(correction_.rows, 1);
        for (int i = 0; i < pinCount; ++i) values(i) = -base(pins_[i]);
        if (screen_ == 0) values(pinCount) = -cv::sum(rhs)[0];
        const cv::Mat1d coeff = correction_ * values;
        std::vector<float> out(base.total());
        for (int p = 0; p < base.rows * base.cols; ++p) {
            double value = base(p) + (screen_ == 0 ? coeff(pinCount) : 0.);
            for (int i = 0; i < pinCount; ++i) value += coeff(i) * responses_[i](p);
            out[p] = static_cast<float>(value);
        }
        for (int i : pins_) {
            if constexpr (Side == 3) {
                if (!(std::abs(out[i]) <= 1e-6f))
                    throw std::runtime_error("Guide constraint residual exceeds tolerance");
            }
            out[i] = 0;
        }
        return out;
    }
};

float bell(float delta, float width)
{
    return std::exp(-0.5f * square(delta / width));
}

void selectBand(Edge& e, const std::vector<float>& h, float width)
{
    const float midpoint = 0.5f * (h[e.a] + h[e.b]);
    double total = 0, mass = 0, shift = 0;
    for (int d = 0; d < kDepth; ++d) {
        const float w = bell(d - kRadius - midpoint, width);
        total += w;
        mass += w * e.mass[d];
        shift += w * e.shift[d];
    }
    e.slope = static_cast<float>(shift / (mass + 0.002f * width));
    e.confidence = std::clamp(static_cast<float>(1.25 * mass / (total + 1e-6) + 0.15), 0.15f, 1.f);
}

float nearbyRidge(const float* signal, float height)
{
    double weighted = 0, mass = 0;
    for (int d = 0; d < kDepth; ++d) {
        const float delta = d - kRadius - height;
        const float affinity = bell(delta, 3.24f) * signal[d];
        weighted += affinity * delta;
        mass += affinity;
    }
    return height + std::clamp(static_cast<float>(weighted / (mass + 0.1)), -2.f, 2.f);
}

template<int Side>
std::vector<float> fitPhase(int rows, int cols, std::span<const float> profiles, double bend, double ridge)
{
    if (rows < 21 || rows > 181 || cols < 21 || cols > 181 ||
        profiles.size() != static_cast<std::size_t>(rows * cols * kDepth))
        throw std::invalid_argument("Expected a 21..181 by 21..181 grid of 89 samples");
    if (std::any_of(profiles.begin(), profiles.end(), [](float v) { return !(v >= 0 && v <= 1); }))
        throw std::invalid_argument("Expected finite prediction scores in [0,1]");
    const auto [low, high] = std::minmax_element(profiles.begin(), profiles.end());
    if (*low == *high)
        throw std::invalid_argument("Constant prediction field");

    cv::Mat1f input(rows * cols, kDepth);
    std::copy(profiles.begin(), profiles.end(), input[0]);
    auto edges = measureEdges(analyticSignal(input, rows, cols), rows, cols);
    const auto ridges = smooth(input, rows, cols, 0.55, 1.);
    const PinnedFit<Side> freeFit(rows, cols, bend, 0.), ridgeFit(rows, cols, bend, ridge);
    std::vector<float> h(rows * cols), target(h.size());
    for (float width : {18.f, 11.f, 7.f, 5.2f, 3.8f, 3.5f}) {
        for (auto& edge : edges) selectBand(edge, h, width);
        const bool attract = width <= 6.5f;
        if (attract)
            for (int i = 0; i < rows * cols; ++i) target[i] = nearbyRidge(ridges[i], h[i]);
        const auto& fit = attract ? ridgeFit : freeFit;
        h = fit.solve(edges, target, {});
        for (int pass = 0; pass < 3; ++pass) h = fit.solve(edges, target, h);
        for (auto& v : h) {
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite corner fit");
            v = std::clamp(v, -42.f, 42.f);
        }
    }
    return h;
}

} // namespace

std::vector<float> fitCornerPhase(int rows, int cols, std::span<const float> profiles)
{
    return fitPhase<2>(rows, cols, profiles, 1.5, 0.002);
}

std::vector<float> fitGuidePhase(int rows, int cols, std::span<const float> profiles)
{
    if (rows != 161 || cols != 161)
        throw std::invalid_argument("Expected a 161 by 161 grid for nine guides");
    return fitPhase<3>(rows, cols, profiles, 4.5, 0.0005);
}

} // namespace vc::snap
