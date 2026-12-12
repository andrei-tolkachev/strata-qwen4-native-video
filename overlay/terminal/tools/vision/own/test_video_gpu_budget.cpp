// Host-only tests for V4 allocation guards; never claims CUDA execution.
#include "video_gpu_budget.h"
#include <cstdio>
using namespace strata_vit;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#x); return 1; } } while(0)
int main() {
    size_t n = 0, mx = std::numeric_limits<size_t>::max();
    CHECK(video_allocation_bytes(32,4,128,256,n) && n==128);
    CHECK(!video_allocation_bytes(33,4,128,256,n) && n==0);
    CHECK(!video_allocation_bytes(0,4,257,256,n));
    CHECK(video_allocation_bytes(32,4,128,0,n) && n==128);
    CHECK(!video_allocation_bytes(mx,4,0,0,n));
    CHECK(!video_allocation_bytes(1,1,mx,0,n));
    CHECK(!video_allocation_bytes(1,0,0,0,n));
    CHECK(video_allocation_bytes(mx,1,0,0,n) && n==mx);
    VitGeometry g; g.projector="qwen3vl_merger"; g.patch=16; g.merge=2; g.patch_taps=2; g.head_dim=72;
    std::string err;
    CHECK(video_gpu_limits(g,4,1048576,err));
    CHECK(video_gpu_limits(g,8160,1048576,err)); // 1920x1088
    CHECK(!video_gpu_limits(g,8164,1048576,err));
    CHECK(!video_gpu_limits(g,3,1048576,err));
    CHECK(!video_gpu_limits(g,5,1048576,err));
    CHECK(!video_gpu_limits(g,4,0,err));
    g.patch_taps=1; CHECK(!video_gpu_limits(g,4,1048576,err)); g.patch_taps=2;
    g.head_dim=100; CHECK(!video_gpu_limits(g,4,1048576,err));
    std::puts("V4 host GPU budget checks PASS (16 checks; no CUDA execution)");
    return 0;
}
