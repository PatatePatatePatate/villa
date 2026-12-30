// Compare CPU compositing on the same PHerc0139 w027 stack in different layouts.
#include "vc_reader/composite.hpp"
#include "reducer.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace vc = vcr::composite;
using M = vc::Method;
int main(int argc, char** argv) {
    constexpr std::size_t n = 512*1024, layers = 28;
    if (argc != 2) throw std::invalid_argument("pass path to stack.u8");
    std::vector<uint8_t> bytes(n*layers);
    std::ifstream in(argv[1], std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) throw std::runtime_error("short file");
    std::vector<float> x(bytes.begin(),bytes.end()), buf(n*layers+8192), reference(n), result(n);
    const char* names[] = {"Mean","Max","Min","Median","MinAbs","Alpha","BeerLambert"};
    auto differences = [&](const float* y){
        int count = 0;
        for (std::size_t i=0;i<n;++i)
            count += std::bit_cast<uint32_t>(reference[i]) != std::bit_cast<uint32_t>(y[i]);
        return count;
    };
    std::puts("method,delta,repetitions,max_mismatches,median_ms");
    for (M m : {M::Mean,M::Max,M::Min,M::Median,M::MinAbs,M::Alpha,M::BeerLambert}) {
        vc::Options opt;
        opt.method=m;
        for (std::size_t p=0; p<n; ++p) {
            vc::detail::Reducer r(opt);
            for (std::size_t k=0;k<layers && !r.done;++k) r.add(x[k*n+p]);
            reference[p]=r.result();
        }
        vc::reduce(x.data(),layers,n,opt,result.data());
        for (int delta : { -10000000, -1024, 0, 513, 4096, int(n) }) {
            std::vector<double> times;
            int worst=0;
            const int timesToRun=delta==-10000000 ? 5 : 3;
            for(int run=0;run<timesToRun;++run) {
                float* input=buf.data()+4096;
                std::copy(x.begin(),x.end(),input);
                float* out=delta==-10000000 ? result.data() : input+delta;
                auto a=std::chrono::steady_clock::now();
                vc::reduce(input,layers,n,opt,out);
                auto b=std::chrono::steady_clock::now();
                times.push_back(std::chrono::duration<double,std::milli>(b-a).count());
                worst=std::max(worst,differences(out));
            }
            std::sort(times.begin(),times.end());
            std::printf("%s,",names[int(m)]);
            if(delta==-10000000) std::printf("separate,"); else std::printf("%d,",delta);
            std::printf("%d,%d,%.4f\n",timesToRun,worst,times[times.size()/2]);
            std::fflush(stdout);
        }
    }
}
