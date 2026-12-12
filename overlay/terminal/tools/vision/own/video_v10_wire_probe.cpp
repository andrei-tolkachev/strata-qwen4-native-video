// Host-only test of the exact framed C++ worker loop. Not GPU computation.
#include "video_stream.h"
using namespace strata_vit;
int main(int argc, char** argv) {
    const bool poison = argc == 2 && std::string(argv[1]) == "nonfinite";
    if (!video_stream_platform()) return 1;
    VitGeometry g; g.patch=16; g.merge=2; g.out_dim=12;
    std::string err;
    const auto encode=[poison](const ImageU8& a,const ImageU8& b,std::vector<float>& out,int& nx,int& ny,std::string&) {
        nx=a.w/32; ny=a.h/32;
        out.assign((size_t)nx*ny*12,poison ? std::numeric_limits<float>::quiet_NaN() : (float)a.rgb[0]*100.0f+b.rgb[0]); return true;
    };
    return video_stream_rgb_pairs(64,32,g,encode,err) ? 0 : 1;
}
