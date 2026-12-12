// V4 private streaming worker (CUDA only). No SVE1 changes or public endpoint.
// SVC4 ready header, then one fixed-size float32 embedding per RGB8 pair.
// Never uses CPU fallback. The parent owns session, PTS and cancellation.
#include "vit_gpu.h"
#include "video_stream.h"
#include <cmath>
#include <exception>
using namespace strata_vit;
static int fail(const std::string& msg) { std::fprintf(stderr, "video-cuda: %s\n", msg.c_str()); return 1; }
static bool ready(const VitGeometry& g, int w, int h, size_t bytes, bool framed) {
    const uint32_t fields[] = {(uint32_t)g.patch, (uint32_t)g.merge,
                               (uint32_t)(w/g.align()), (uint32_t)(h/g.align()), (uint32_t)g.out_dim};
    const uint64_t owned = bytes;
    return std::fwrite(framed ? "SVCX" : "SVC4",1,4,stdout) == 4 && std::fwrite(fields,4,5,stdout) == 5 &&
           std::fwrite(&owned,8,1,stdout) == 1 && std::fflush(stdout) == 0;
}
int main(int argc, char** argv) try {
    if (!video_stream_platform()) return fail("requires binary little-endian IEEE754 float32 stream");
    if (argc != 7) return fail("usage: strata-vision-video-cuda MMPROJ WIDTH HEIGHT DEVICE VRAM_MIB video|image|video-v10");
    int w,h,device,mib;
    if (!video_stream_integer(argv[2],w,1,8192) || !video_stream_integer(argv[3],h,1,8192) ||
        !video_stream_integer(argv[4],device,0,1023) || !video_stream_integer(argv[5],mib,1,1048576) ||
        (uint64_t)w*h > 1920ull*1088ull || (uint64_t)mib*1048576 > std::numeric_limits<size_t>::max())
        return fail("invalid raster, device or VRAM budget");
    std::string mode=argv[6], err;
    bool image = mode == "image"; // qualification of still-image path on the same weights
    const bool framed = mode == "video-v10";
    if (mode != "video" && !image && !framed) return fail("invalid mode");
    Gguf gg; VitGeometry g;
    if (!gg.open(argv[1],err) || !vit_geometry_from_gguf(gg,g,err) || !vit_geometry_supported(g,err)) return fail(err);
    if (!video_stream_raster(w,h,g)) return fail("requires aligned two-tap tower");
    VitGpu tower;
    const int patches = (w/g.patch)*(h/g.patch);
    const size_t budget=(size_t)mib*1048576;
    if (!tower.load_video(gg,g,device,patches,budget,err,framed)) return fail(err);
    const size_t loaded = tower.device_bytes();
    if (!loaded || loaded > budget || !ready(g,w,h,loaded,framed)) return fail("invalid allocation accounting or ready write failed");
    if (framed) {
        auto raw_encode = [&](const ImageU8& a, const ImageU8& b, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
            if (!tower.encode_rgb_pair(a,b,rows,nx,ny,e)) return false;
            if (tower.device_bytes()!=loaded) { e="unexpected device allocation growth at fixed raster"; return false; }
            return true;
        };
        return video_stream_rgb_pairs(w,h,g,raw_encode,err) ? 0 : fail(err);
    }
    auto encode = [&](const PreparedImage& a, const PreparedImage& b, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
        const bool ok = image ? tower.encode(a,rows,nx,ny,e) : tower.encode_pair(a,b,rows,nx,ny,e);
        if (!ok) return false;
        if (tower.device_bytes() != loaded) { e="unexpected device allocation growth at fixed raster"; return false; }
        if (image) for (float v : rows) if (!std::isfinite(v)) { e="nonfinite image embedding"; return false; }
        return true;
    };
    return video_stream_pairs(w,h,g,image,encode,err) ? 0 : fail(err);
} catch (const std::exception& e) { return fail(e.what()); }
