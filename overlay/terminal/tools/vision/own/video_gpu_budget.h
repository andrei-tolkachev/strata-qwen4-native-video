// V4: checked allocation accounting and spatial bound, shared by CUDA and
// host-only unit tests. No CUDA headers or external dependencies here.
#pragma once
#include "vit_geometry.h"
#include <cstddef>
#include <limits>

namespace strata_vit {
inline bool video_allocation_bytes(size_t elements, size_t item_size, size_t used,
                                   size_t limit, size_t& allocation) {
    allocation = 0;
    if (item_size == 0 || elements > std::numeric_limits<size_t>::max() / item_size) return false;
    const size_t n = elements * item_size;
    if (n > std::numeric_limits<size_t>::max() - used) return false;
    if (limit && (used > limit || n > limit - used)) return false;
    allocation = n;
    return true;
}

inline bool video_gpu_limits(const VitGeometry& g, int max_patches,
                             size_t budget_bytes, std::string& err) {
    if (!vit_geometry_supported(g, err)) return false;
    if (g.patch_taps != 2 || g.patch <= 0 || g.patch > 128 || g.merge != 2 ||
        g.projector != "qwen3vl_merger" || g.head_dim <= 0 || g.head_dim > 96 || g.head_dim % 4) {
        err = "video requires a supported two-tap CUDA Qwen tower"; return false;
    }
    // V3's raster limit: one slice, not the number of frames in the clip.
    if (max_patches < 4 || max_patches % 4 ||
        (uint64_t)max_patches * g.patch * g.patch > 1920ull * 1088ull || budget_bytes == 0) {
        err = "invalid video spatial or device byte budget"; return false;
    }
    return true;
}
} // namespace strata_vit
