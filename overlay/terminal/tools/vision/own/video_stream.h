// Internal V3/V4 fixed-shape streaming helpers. One RGB8 frame or temporal
// pair and one output slice at a time; no timestamps on this private wire.
#pragma once
#include "image_prep.h"
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace strata_vit {
inline bool video_stream_platform() {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1) return false;
#endif
    const uint16_t one = 1;
    return *reinterpret_cast<const unsigned char*>(&one) == 1 && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559;
}
inline bool video_stream_integer(const char* s, int& out, int min, int max) {
    char* end = nullptr; errno = 0;
    long n = std::strtol(s, &end, 10);
    if (errno || end == s || *end || n < min || n > max) return false;
    out = (int)n; return true;
}
inline bool video_stream_raster(int w, int h, const VitGeometry& g) {
    return g.patch_taps == 2 && g.patch > 0 && g.patch <= 128 && g.merge == 2 &&
           w > 0 && h > 0 && w <= 8192 && h <= 8192 &&
           (uint64_t)w*h <= 1920ull*1088ull && w % g.align() == 0 && h % g.align() == 0;
}
// Callback owns tower; rows are little-endian float32. EOF must be on record
// boundary, so even a partial write from the caller cannot masquerade as EOF.
template <class Encode>
bool video_stream_pairs(int w, int h, const VitGeometry& g, bool image,
                        Encode encode, std::string& err) {
    ImageU8 rgb; rgb.w = w; rgb.h = h; rgb.rgb.resize((size_t)w*h*3);
    PreparedImage a,b; std::vector<float> rows; int nx = 0, ny = 0;
    auto read_frame = [&](){ return std::fread(rgb.rgb.data(),1,rgb.rgb.size(),stdin); };
    while (true) {
        size_t got = read_frame();
        if (!got && std::feof(stdin) && !std::ferror(stdin)) return true;
        if (got != rgb.rgb.size()) { err = "truncated first frame"; return false; }
        if (!prepare_video_frame(rgb,g,a,err)) return false;
        if (!image) {
            if (read_frame() != rgb.rgb.size()) { err = "truncated second frame"; return false; }
            if (!prepare_video_frame(rgb,g,b,err)) return false;
        }
        if (!encode(a,b,rows,nx,ny,err)) return false;
        if (nx != w/g.align() || ny != h/g.align() || rows.size() != (size_t)nx*ny*g.out_dim) {
            err = "unexpected output shape"; return false;
        }
        // V12: a bad numeric row must never reach staging, exact token counting
        // or the V9 cache. The GGUF GENI loader also checks finite values.
        if (!std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v); })) {
            err = "nonfinite video embedding"; return false;
        }
        if (std::fwrite(rows.data(),sizeof(float),rows.size(),stdout) != rows.size() || std::fflush(stdout)) {
            err = "output write failed"; return false;
        }
    }
}
// V10 framed mode: each PAIR is followed by one embedding; DONE is an
// explicit selection barrier. EOF is legal only after a DONE (or zero work).
// Independent of CUDA, so the wire can be tested by a host-only executable.
template <class Encode>
bool video_stream_rgb_pairs(int w, int h, const VitGeometry& g,
                            Encode encode, std::string& err) {
    ImageU8 a,b; a.w=b.w=w; a.h=b.h=h;
    a.rgb.resize((size_t)w*h*3); b.rgb.resize(a.rgb.size());
    std::vector<float> rows; int nx=0,ny=0; bool dirty=false;
    for (;;) {
        char op[4]; size_t n=std::fread(op,1,4,stdin);
        if (!n && std::feof(stdin) && !std::ferror(stdin) && !dirty) return true;
        if (n!=4) { err="truncated command or missing selection barrier"; return false; }
        if (!std::memcmp(op,"DONE",4)) {
            if (!dirty) { err="empty selection barrier"; return false; }
            if (std::fwrite("DONE",1,4,stdout)!=4 || std::fflush(stdout)) { err="barrier write failed"; return false; }
            dirty=false; continue;
        }
        if (std::memcmp(op,"PAIR",4)) { err="unknown command"; return false; }
        if (std::fread(a.rgb.data(),1,a.rgb.size(),stdin)!=a.rgb.size() ||
            std::fread(b.rgb.data(),1,b.rgb.size(),stdin)!=b.rgb.size()) { err="truncated RGB8 pair"; return false; }
        if (!encode(a,b,rows,nx,ny,err)) return false;
        if (nx!=w/g.align() || ny!=h/g.align() || rows.size()!=(size_t)nx*ny*g.out_dim) {
            err="unexpected output shape"; return false;
        }
        // V12: a bad numeric row must never reach staging, exact token counting
        // or the V9 cache. The GGUF GENI loader also checks finite values.
        if (!std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v); })) {
            err = "nonfinite video embedding"; return false;
        }
        if (std::fwrite(rows.data(),sizeof(float),rows.size(),stdout)!=rows.size() || std::fflush(stdout)) {
            err="output write failed"; return false;
        }
        dirty=true;
    }
}
} // namespace strata_vit
