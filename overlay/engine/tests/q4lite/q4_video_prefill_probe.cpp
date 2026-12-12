// CPU-only integration probe of the same parser and PLE kernel used by GGUF GENI.
// Output includes the entire position table, row offsets and actual PLE hashes.
#include "strata/core/video_prefill.hpp"
#include "strata/kernels/ngram.hpp"
#include <fstream>
#include <iostream>
using namespace strata::core::video_prefill;
int main(int argc, char** argv) {
    if (argc != 6) return 3;
    std::ifstream input(argv[2]);
    std::vector<int64_t> ids;
    int64_t id;
    while (input >> id) ids.push_back(id);
    if (!input.eof()) return 3;
    const auto cells=std::stoll(argv[3]), dim=std::stoll(argv[4]);
    Prompt p; p.positions={-123}; p.rows={123}; p.has_video=true;
    std::string err;
    if (!load(argv[1],ids,cells,dim,std::stoi(argv[5])!=0,p,err)) {
        if (p.positions!=std::vector<int32_t>{-123} || p.rows!=std::vector<float>{123} || !p.has_video || !p.records.empty()) return 4;
        std::cout << "ERR " << err << '\n'; return 2;
    }
    using namespace strata::kernels;
    auto c=ple_artifact_consts();
    std::cout<<"OK "<<p.records.size()<<' '<<p.has_video<<'\n';
    for (size_t i=0;i<size_t(cells);++i) {
        std::cout<<p.positions[i*3]<<' '<<p.positions[i*3+1]<<' '<<p.positions[i*3+2];
        if (i<ids.size()) {
            auto off=p.offsets[i];
            std::cout<<' '<<(off==no_row?-1LL:static_cast<long long>(off));
            int32_t prev[2]={i>=2?int32_t(ids[i-2]):-1,i>=1?int32_t(ids[i-1]):-1};
            int32_t tok=int32_t(ids[i]); uint32_t rows[PLE_N_HEADS];
            ngram_rows(&tok,prev,1,c,rows);
            for (auto v:rows) std::cout<<' '<<v;
        }
        std::cout<<'\n';
    }
    return 0;
}
