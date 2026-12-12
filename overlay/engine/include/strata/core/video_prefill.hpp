// V5: typed visual records for Qwen4 GGUF GENI. No CUDA dependency.
// SVE1 is unchanged; SVE5 is one native temporal slice (not a still image).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::core::video_prefill {
inline constexpr int64_t image_pad = 248056, video_pad = 248057;
inline constexpr int64_t vision_start = 248053, vision_end = 248054;
inline constexpr uint32_t image_magic = 0x31455653u, video_magic = 0x35455653u;
inline constexpr uint64_t max_embedding_bytes = 2ull << 30;
struct Record {
    uint32_t magic, n, nx, ny;
    size_t off; // float offset, not a pointer (valid across vector moves)
    int64_t start = -1;
    bool video() const { return magic == video_magic; }
    int64_t pad() const { return video() ? video_pad : image_pad; }
};
struct Prompt {
    std::vector<Record> records;
    std::vector<float> rows;
    std::vector<int32_t> positions;
    std::vector<size_t> offsets; // per token; no_row for text
    bool has_video = false;
};
inline constexpr size_t no_row = std::numeric_limits<size_t>::max();
inline uint32_t le32(const unsigned char* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
inline bool host_f32le() {
    const uint32_t x = 1;
    return sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && *reinterpret_cast<const unsigned char*>(&x) == 1;
}
// All validation happens in a local object. A bad file must never change resident
// RoPE, KV, or row pointers. The caller uploads only the successful result.
inline bool load(const std::string& path, const std::vector<int64_t>& ids, int64_t cells,
                 int64_t dim, bool allow_video, Prompt& result, std::string& err) {
    auto fail = [&](const char* msg) { err = msg; return false; };
    if (!host_f32le() || dim <= 0 || dim > 65536 || cells < 1 || cells > INT32_MAX ||
        ids.empty() || ids.size() >= static_cast<uint64_t>(cells)) return fail("invalid visual context or embedding width");
    const size_t n = ids.size();
    // Limit allocation by actual placeholder count and absolute byte ceiling.
    uint64_t expected = 0;
    for (auto id : ids) if (id == image_pad || (allow_video && id == video_pad)) ++expected;
    if (!expected || expected > max_embedding_bytes / (4ull * uint64_t(dim))) return fail("visual embedding byte budget exceeded or no placeholders");
    struct CloseFile { void operator()(FILE* file) const { if (file) std::fclose(file); } };
    std::unique_ptr<FILE, CloseFile> f(std::fopen(path.c_str(), "rb"));
    if (!f) return fail("cannot open visual embedding file");
    try {
        Prompt tmp;
        size_t used = 0;
        // Preflight each record against the prompt BEFORE allocating its payload.
        // Read a small bounded chunk first; no huge allocation for a tiny corrupt file.
        size_t i = 0, pos = 0;
        tmp.positions.resize(size_t(cells) * 3);
        tmp.offsets.assign(n, no_row);
        auto put = [&](size_t cell, size_t t, size_t h, size_t w) {
            tmp.positions[cell * 3] = int32_t(t);
            tmp.positions[cell * 3 + 1] = int32_t(h);
            tmp.positions[cell * 3 + 2] = int32_t(w);
        };
        auto is_pad = [&](int64_t x) { return x == image_pad || (allow_video && x == video_pad); };
        std::array<float, 4096> scratch{};
        while (i < n) {
            if (!is_pad(ids[i])) { put(i, pos, pos, pos); ++i; ++pos; continue; }
            unsigned char hdr[20];
            if (std::fread(hdr, 1, sizeof hdr, f.get()) != sizeof hdr) return fail("missing or truncated visual record header");
            Record r{le32(hdr), le32(hdr+4), le32(hdr+8), le32(hdr+12), tmp.rows.size(), int64_t(i)};
            if ((r.magic != image_magic && (!allow_video || r.magic != video_magic)) ||
                !r.n || !r.nx || !r.ny || uint64_t(r.nx)*r.ny != r.n || le32(hdr+16) != uint64_t(dim))
                return fail("invalid visual record type, grid or embedding width");
            if (r.n > n-i || r.n > expected-used || r.pad() != ids[i]) return fail("visual record does not match prompt modality or count");
            for (size_t j=0; j<r.n; ++j) if (ids[i+j] != r.pad()) return fail("visual placeholder run has wrong length or modality");
            // Legacy images keep their established framing. Video chunks must be
            // individually delimited, with a timestamp before each start token.
            if (r.video() && (i < 2 || ids[i-1] != vision_start || i+r.n >= n || ids[i+r.n] != vision_end ||
                             is_pad(ids[i-2]) || ids[i-2] == vision_start || ids[i-2] == vision_end))
                return fail("video slice needs timestamp text and its own vision delimiters");
            const size_t cnt = size_t(r.n)*size_t(dim);
            for (size_t left=cnt; left;) {
                const size_t take=std::min(left,scratch.size());
                if (std::fread(scratch.data(),sizeof(float),take,f.get()) != take) return fail("short visual embedding payload");
                if (!std::all_of(scratch.begin(),scratch.begin()+take,[](float x){return std::isfinite(x);})) return fail("nonfinite visual embedding");
                tmp.rows.insert(tmp.rows.end(),scratch.begin(),scratch.begin()+take);
                left-=take;
            }
            for (size_t j=0;j<r.n;++j) {
                put(i+j,pos,pos+j/r.nx,pos+j%r.nx);
                tmp.offsets[i+j]=r.off+j*size_t(dim);
            }
            pos += std::max(r.nx,r.ny);
            i += r.n;
            used += r.n;
            tmp.has_video |= r.video();
            tmp.records.push_back(r);
        }
        if (used != expected || is_pad(ids.back())) return fail("visual prompt has unmatched or terminal placeholders");
        if (std::fgetc(f.get()) != EOF || std::ferror(f.get())) return fail("extra or unreadable visual record bytes");
        // pos <= n because max(nx,ny) <= nx*ny. Decode uses the same delta.
        for (size_t c=n;c<size_t(cells);++c,++pos) put(c,pos,pos,pos);
        result=std::move(tmp);
        err.clear();
        return true;
    } catch (const std::bad_alloc&) { return fail("visual host allocation failed"); }
      catch (const std::length_error&) { return fail("visual host allocation size invalid"); }
}
} // namespace strata::core::video_prefill
