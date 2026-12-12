// V3 qualification/engineering helper. Not the SVE1 image reader or a public API.
// Fixed aligned raster, stream of two packed RGB8 frames per record, little-endian
// IEEE754 float32 output (grid_h * grid_w * out_dim values per record). EOF only
// between pairs is valid. The driver owns timestamps, cancellation and staging.
#include "vit_cpu.h"
#include "vit_ref.h"
#include "video_stream.h"
using namespace strata_vit;
static int fail(const std::string& msg) { std::fprintf(stderr, "video-cpu: %s\n", msg.c_str()); return 1; }
int main(int argc, char** argv) {
    if (!video_stream_platform()) return fail("requires binary little-endian IEEE754 float32 stream");
    if (argc != 6) return fail("usage: strata-vision-video-cpu MMPROJ WIDTH HEIGHT THREADS cpu|ref|image-cpu|image-ref");
    int w,h,nth;
    if (!video_stream_integer(argv[2],w,1,8192) || !video_stream_integer(argv[3],h,1,8192) ||
        !video_stream_integer(argv[4],nth,1,256) || (uint64_t)w*h>1920ull*1088ull)
        return fail("invalid raster or threads");
    std::string mode = argv[5], err;
    bool ref = mode == "ref" || mode == "image-ref", image = mode == "image-ref" || mode == "image-cpu";
    if (!ref && mode != "cpu" && mode != "image-cpu") return fail("invalid mode");
    Gguf gg; VitGeometry g;
    if (!gg.open(argv[1],err) || !vit_geometry_from_gguf(gg,g,err) || !vit_geometry_supported(g,err)) return fail(err);
    if (!video_stream_raster(w,h,g)) return fail("requires aligned two-tap tower");
    VitRef oracle; VitCpu fast;
    if (!(ref ? oracle.load(gg,g,err) : fast.load(gg,g,err))) return fail(err);
    auto encode = [&](const PreparedImage& a, const PreparedImage& b, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
        return ref ? (image ? oracle.encode(a,nth,rows,nx,ny,e) : oracle.encode_pair(a,b,nth,rows,nx,ny,e))
                   : (image ? fast.encode(a,nth,rows,nx,ny,e) : fast.encode_pair(a,b,nth,rows,nx,ny,e));
    };
    return video_stream_pairs(w,h,g,image,encode,err) ? 0 : fail(err);
}
