#include "CornerPhase.hpp"
#include "PinnedGrid.hpp"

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

struct BandEdge {
    int a, b;
    float slope, confidence;
};

struct Edge : BandEdge {
    std::array<float, kDepth> shift, mass;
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

    std::vector<float> solve(const cv::Mat1d& rhs) const
    {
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

template<class E>
cv::Mat1d phaseRhs(cv::Size size, const std::vector<E>& edges, const std::vector<float>& target,
                   const std::vector<float>& previous, double screen)
{
    cv::Mat1d rhs(size, 0.);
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
    if (screen != 0)
        for (int p = 0; p < rhs.rows * rhs.cols; ++p)
            rhs(p) += static_cast<float>(screen) * target[p];
    return rhs;
}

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

// The base fit has finished using the edge profiles. Reuse them for path
// integration, filtering along depth only, in batches of one grid width.
// Each square grid has 2*n*(n-1) edges, so all batches are complete.
void preparePaths(std::vector<Edge>& edges, int n)
{
    cv::Mat1f src(2 * n, kDepth), blurred;
    for (std::size_t first = 0; first < edges.size(); first += n) {
        for (int i = 0; i < n; ++i) {
            const auto& edge = edges[first + i];
            std::copy_n(edge.mass.data(), kDepth, src[2 * i]);
            std::copy_n(edge.shift.data(), kDepth, src[2 * i + 1]);
        }
        blurAxis(src, blurred, kDepth, 1, 2.);
        for (int i = 0; i < n; ++i) {
            auto& edge = edges[first + i];
            for (int d = 0; d < kDepth; ++d) {
                edge.mass[d] = blurred(2 * i, d);
                edge.shift[d] = blurred(2 * i + 1, d) / (edge.mass[d] + 0.006f);
            }
        }
    }
}

struct Path {
    float height = 0, cost = 0, distance = 0;
};

struct Arrival {
    double height, cost;
};

Arrival advance(const Path& parent, const Edge& edge, int sign)
{
    // At |height| <= 42 and |shift| <= 3.4 even the midpoint is strictly
    // inside [-44,44], so the two interpolating bins are always available.
    auto sample = [](const auto& samples, double d) {
        const int j = static_cast<int>(d);
        return samples[j] + (d - j) * (samples[j + 1] - samples[j]);
    };
    const float d = parent.height + kRadius;
    const double mid = d + 0.5 * sign * sample(edge.shift, d);
    return {parent.height + sign * sample(edge.shift, mid), parent.cost + (1. - sample(edge.mass, mid))};
}

// The two predecessors represent fractions t and 1-t of all shortest paths
// to this vertex. Downweight paths crossing unreliable edges in log space.
Path mergePaths(Arrival row, Arrival col, int rows, int distance)
{
    if (rows == 0) row = col;
    if (rows == distance) col = row;
    const float t = float(rows) / distance;
    const double low = std::min(row.cost, col.cost);
    const double u = t * std::exp(-0.5 * (row.cost - low));
    const double v = (1.f - t) * std::exp(-0.5 * (col.cost - low));
    const double h = (u * row.height + v * col.height) / (u + v);
    return {static_cast<float>(std::clamp(h, -42., 42.)),
            static_cast<float>(low - 2. * std::log(u + v)), static_cast<float>(distance)};
}

template<std::size_t Count>
float weightedHeight(const std::array<Path, Count>& paths, const std::array<float, Count>& weight)
{
    float height = 0;
    for (int pass = 0; pass <= 3; ++pass) {
        float total = 0, sum = 0;
        for (std::size_t i = 0; i < Count; ++i) {
            float w = weight[i];
            if (pass) w /= std::sqrt(1.f + square((paths[i].height - height) / 3.f));
            total += w;
            sum += w * paths[i].height;
        }
        height = sum / total;
    }
    return height;
}

template<std::size_t Count>
float consensus(const std::array<Path, Count>& paths)
{
    float best = paths.front().cost;
    for (const auto& p : paths) best = std::min(best, p.cost);
    std::array<float, Count> weight;
    for (std::size_t i = 0; i < Count; ++i)
        weight[i] = std::exp(-0.1f * (paths[i].cost - best)) / (24.f + paths[i].distance);

    return weightedHeight(paths, weight);
}

template<int Side>
auto guidePaths(int n, std::vector<Edge>& edges)
{
    preparePaths(edges, n);
    std::vector<std::array<Path, Side * Side>> paths(n * n);
    // Visit guide..0, then guide+1..n-1 on each axis. Both Manhattan
    // predecessors have already been visited, with no sorting or path queue.
    const int pitch = (n - 1) / (Side - 1);
    for (int g = 0; g < Side * Side; ++g) {
        const int y = (g / Side) * pitch, x = (g % Side) * pitch;
        for (int i = 0; i < n; ++i) {
            const int r = i <= y ? y - i : i;
            const int dr = (r > y) - (r < y);
            for (int j = 0; j < n; ++j) {
                const int c = j <= x ? x - j : j;
                const int dc = (c > x) - (c < x);
                const int distance = std::abs(r - y) + std::abs(c - x);
                if (distance == 0) continue;
                const int p = r * n + c;
                Arrival row{}, col{};
                if (dr) {
                    const int q = p - dr * n;
                    row = advance(paths[q][g], edges[std::min(p, q)], dr);
                }
                if (dc) {
                    const int edge = n * (n - 1) + r * (n - 1) + std::min(c, c - dc);
                    col = advance(paths[p - dc][g], edges[edge], dc);
                }
                paths[p][g] = mergePaths(row, col, std::abs(r - y), distance);
            }
        }
    }
    return paths;
}

template<int Side>
void reconcilePaths(int n, const cv::Mat1f& input, std::vector<Edge>& edges, std::vector<float>& h)
{
    const auto paths = guidePaths<Side>(n, edges);

    // Favor phase where it already has strong support. Smooth only the
    // bounded correction, keeping every guide at zero.
    std::vector<float> step(n * n);
    for (int p = 0; p < n * n; ++p) {
        const float d = h[p] + kRadius;
        const int j = static_cast<int>(d);
        const double t = double(d) - j;
        const float support = static_cast<float>((1. - t) * input(p, j) + t * input(p, j + 1));
        const float delta = consensus(paths[p]) - h[p];
        step[p] = (0.7f - 0.4f * support) * delta / std::sqrt(1.f + square(0.1f * delta));
    }
    const auto rhs = phaseRhs<Edge>({n, n}, {}, step, {}, 0.25);
    const auto correction = PinnedFit<Side>(n, n, 1.5, 0.25).solve(rhs);
    for (int p = 0; p < n * n; ++p) {
        if (!std::isfinite(correction[p])) throw std::runtime_error("Non-finite path correction");
        h[p] = std::clamp(h[p] + correction[p], -42.f, 42.f);
    }
}

void validateProfiles(std::span<const float> profiles)
{
    if (std::any_of(profiles.begin(), profiles.end(), [](float v) { return !(v >= 0 && v <= 1); }))
        throw std::invalid_argument("Expected finite prediction scores in [0,1]");
    const auto [low, high] = std::minmax_element(profiles.begin(), profiles.end());
    if (*low == *high)
        throw std::invalid_argument("Constant prediction field");
}

// All charts share one coarse-to-fine schedule and three robust updates per
// band. The provider returns edges in vertical then horizontal row-major order.
template<class Solver, class Prepare>
std::vector<float> fitBands(int rows, int cols, double ridge, const Solver& freeFit, const Solver& ridgeFit,
                            Prepare prepare)
{
    std::vector<float> h(rows * cols), target(h.size());
    for (float width : {18.f, 11.f, 7.f, 5.2f, 3.8f, 3.5f}) {
        const bool attract = width <= 6.5f;
        const auto& edges = prepare(width, h, attract, target);
        const auto& fit = attract ? ridgeFit : freeFit;
        const auto solve = [&](const std::vector<float>& previous) {
            return fit.solve(phaseRhs({cols, rows}, edges, target, previous, attract ? ridge : 0.));
        };
        h = solve({});
        for (int pass = 0; pass < 3; ++pass) h = solve(h);
        for (auto& v : h) {
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite corner fit");
            v = std::clamp(v, -42.f, 42.f);
        }
    }
    return h;
}

template<int Side>
std::vector<float> fitPhase(int rows, int cols, std::span<const float> profiles, double bend, double ridge,
                            bool withPaths = false)
{
    if (rows < 21 || rows > 181 || cols < 21 || cols > 181 ||
        profiles.size() != static_cast<std::size_t>(rows * cols * kDepth))
        throw std::invalid_argument("Expected a 21..181 by 21..181 grid of 89 samples");
    validateProfiles(profiles);
    cv::Mat1f input(rows * cols, kDepth);
    std::copy(profiles.begin(), profiles.end(), input[0]);
    auto edges = measureEdges(analyticSignal(input, rows, cols), rows, cols);
    const auto ridges = smooth(input, rows, cols, 0.55, 1.);
    const PinnedFit<Side> freeFit(rows, cols, bend, 0.), ridgeFit(rows, cols, bend, ridge);
    const auto prepare = [&](float width, const auto& h, bool attract, auto& target) -> const auto& {
        for (auto& edge : edges) selectBand(edge, h, width);
        if (attract)
            for (int i = 0; i < rows * cols; ++i) target[i] = nearbyRidge(ridges[i], h[i]);
        return edges;
    };
    auto h = fitBands(rows, cols, ridge, freeFit, ridgeFit, prepare);
    if (withPaths) reconcilePaths<Side>(rows, input, edges, h);
    return h;
}

void validateWideProfiles(int rows, int cols, std::span<const float> profiles)
{
    const auto valid = [](int n) { return n >= 81 && n <= 641 && (n - 1) % 80 == 0; };
    if (!valid(rows) || !valid(cols) || profiles.size() != std::size_t(rows * cols * kDepth))
        throw std::invalid_argument("Expected 81..641 samples per axis in steps of 80, with 89 depths");
    validateProfiles(profiles);
}

constexpr int kPitch = 80;

// Directions must be vertical then horizontal, both in local row-major
// order for guidePaths. Keep global endpoint indices for the final fit.
std::vector<Edge> cellEdges(int rows, int cols, int top, int left, std::span<const float> profiles)
{
    // Analytic smoothing reaches 3 knots, and edge smoothing another 4.
    constexpr int halo = 7;
    const int first = std::max(0, top - halo), begin = std::max(0, left - halo);
    const int h = std::min(rows, top + kPitch + 1 + halo) - first;
    const int w = std::min(cols, left + kPitch + 1 + halo) - begin;
    cv::Mat1f block(h * w, kDepth);
    for (int r = 0; r < h; ++r)
        std::copy_n(profiles.data() + ((first + r) * cols + begin) * kDepth, w * kDepth, block[r * w]);

    const auto measured = measureEdges(analyticSignal(block, h, w), h, w);
    std::vector<Edge> edges;
    constexpr int count = 2 * kPitch * (kPitch + 1);
    edges.reserve(count);
    for (const auto& e : measured) {
        const int r = first + e.a / w, c = begin + e.a % w;
        const bool down = e.b - e.a == w;
        if (r < top || c < left || r + down > top + kPitch || c + !down > left + kPitch) continue;
        auto& core = edges.emplace_back(e);
        core.a = r * cols + c;
        core.b = core.a + (down ? cols : 1);
    }
    if (edges.size() != count) throw std::runtime_error("Incomplete guide cell");
    return edges;
}

void guideTarget(const std::array<Path, 4>& paths, int r, int c, float& depth, float& agreement)
{
    // Taper a guide to zero at the opposite cell boundary. Both cells on
    // a shared edge then use exactly the same two one-dimensional paths.
    const auto taper = [](int d) { return 1.f - square(square(float(d) / kPitch)); };
    std::array<float, 4> weight;
    for (int i = 0; i < 4; ++i) {
        const float window = taper(r - (i / 2) * kPitch) * taper(c - (i % 2) * kPitch);
        weight[i] = window * std::exp(-.1f * paths[i].cost) / (24.f + paths[i].distance);
    }
    depth = weightedHeight(paths, weight);
    float total = 0, variance = 0;
    for (int i = 0; i < 4; ++i) {
        total += weight[i];
        variance += weight[i] * square(paths[i].height - depth);
    }
    agreement = 1.f / std::hypot(1.f, std::sqrt(variance / total) / 3.f);
}

void measureCell(int rows, int cols, int top, int left, std::span<const float> profiles,
                 std::vector<float>& depth, std::vector<float>& agreement, std::vector<BandEdge>& edges)
{
    constexpr int n = kPitch + 1;
    auto raw = cellEdges(rows, cols, top, left, profiles);
    auto motion = raw; // Path integration smooths the edge profiles in place.
    const auto paths = guidePaths<2>(n, motion);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            const int p = (top + r) * cols + left + c;
            float value, confidence;
            guideTarget(paths[r * n + c], r, c, value, confidence);
            if (((r == 0 && top) || (c == 0 && left)) && std::abs(depth[p] - value) > 1e-4f)
                throw std::runtime_error("Inconsistent shared guide path");
            depth[p] = value;
            agreement[p] = confidence;
        }
    }

    // Shared edges map to the same global slot. The robust fit uses guide
    // agreement for the depth target, and no extra factor on slope errors.
    const int vertical = (rows - 1) * cols;
    for (auto& e : raw) {
        selectBand(e, depth, 3.5f);
        const int pos = e.b - e.a == cols ? e.a : vertical + e.a - e.a / cols;
        edges[pos] = {e.a, e.b, e.slope, 1.f};
    }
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

std::vector<float> fitWidePhase(int rows, int cols, std::span<const float> profiles)
{
    validateWideProfiles(rows, cols, profiles);
    constexpr double bend = 4.5, ridge = .0005;
    const int gr = 1 + (rows - 1) / 80, gc = 1 + (cols - 1) / 80;
    const PinnedGrid freeFit(rows, cols, gr, gc, bend, 0.), ridgeFit(rows, cols, gr, gc, bend, ridge);
    const int vertical = (rows - 1) * cols;
    std::vector<BandEdge> edges(vertical + rows * (cols - 1));

    // Retain full-precision edge profiles for a bounded prefix. Recompute
    // the remaining strips as needed. Only the measurement is tiled, never
    // the fit or its boundary conditions.
    const int strip = 12000 / cols;
    constexpr std::size_t mib = 1024 * 1024;
    const auto cacheBytes = std::min(160 * mib, 224 * mib - profiles.size_bytes());
    const int budget = static_cast<int>(cacheBytes / sizeof(Edge)) / (2 * cols - 1);
    const int keep = budget >= rows ? rows : budget / strip * strip;
    std::vector<Edge> cached;
    cached.reserve(keep * (2 * cols - 1));
    int ready = 0;
    const auto prepare = [&](float width, const auto& h, bool attract, auto& target) -> const auto& {
        const auto select = [&](Edge& e) {
            selectBand(e, h, width);
            const int pos = e.b - e.a == cols ? e.a : vertical + e.a - e.a / cols;
            edges[pos] = e;
        };
        for (auto& edge : cached) select(edge);
        for (int first = attract ? 0 : ready; first < rows; first += strip) {
            const int last = std::min(first + strip, rows);
            // Analytic smoothing reaches 3 rows, edge smoothing 4 more,
            // plus one forward endpoint. Ridge smoothing alone reaches 2.
            const bool measure = first >= ready;
            const int begin = std::max(0, first - (measure ? 7 : 2));
            const int end = std::min(rows, last + (measure ? 8 : 2));
            const int height = end - begin;
            cv::Mat1f input(height * cols, kDepth);
            std::copy_n(profiles.data() + begin * cols * kDepth, input.total(), input[0]);
            if (measure) {
                auto local = measureEdges(analyticSignal(input, height, cols), height, cols);
                for (auto& e : local) {
                    e.a += begin * cols;
                    e.b += begin * cols;
                    if (e.a < first * cols || e.a >= last * cols) continue;
                    select(e);
                    if (first < keep) cached.push_back(e);
                }
            }
            if (attract) {
                const auto ridges = smooth(input, height, cols, .55, 1.);
                for (int i = first * cols; i < last * cols; ++i)
                    target[i] = nearbyRidge(ridges[i - begin * cols], h[i]);
            }
        }
        ready = keep;
        return edges;
    };
    return fitBands(rows, cols, ridge, freeFit, ridgeFit, prepare);
}

std::vector<float> fitWidePathPhase(int rows, int cols, std::span<const float> profiles)
{
    validateWideProfiles(rows, cols, profiles);
    std::vector<float> depth(rows * cols), agreement(depth.size());
    std::vector<BandEdge> edges((rows - 1) * cols + rows * (cols - 1));
    for (int r = 0; r < rows - 1; r += kPitch)
        for (int c = 0; c < cols - 1; c += kPitch)
            measureCell(rows, cols, r, c, profiles, depth, agreement, edges);

    constexpr double screen = .003;
    const PinnedGrid fit(rows, cols, 1 + (rows - 1) / kPitch, 1 + (cols - 1) / kPitch, 4.5, screen);
    auto z = fit.solve(phaseRhs({cols, rows}, edges, depth, {}, screen));
    std::vector<float> target(z.size());
    for (int pass = 0; pass < 3; ++pass) {
        for (std::size_t p = 0; p < z.size(); ++p)
            target[p] = z[p] + agreement[p] * (depth[p] - z[p]);
        z = fit.solve(phaseRhs({cols, rows}, edges, target, z, screen));
    }
    for (auto& v : z) v = std::clamp(v, -42.f, 42.f);
    return z;
}

std::vector<float> fitPathPhase(int rows, int cols, std::span<const float> profiles)
{
    // The path estimator uses the four-corner base settings on both grids.
    if (rows == 81 && cols == 81) return fitPhase<2>(rows, cols, profiles, 1.5, 0.002, true);
    if (rows == 161 && cols == 161) return fitPhase<3>(rows, cols, profiles, 1.5, 0.002, true);
    throw std::invalid_argument("Expected an 81 or 161 square grid for path fitting");
}

} // namespace vc::snap
