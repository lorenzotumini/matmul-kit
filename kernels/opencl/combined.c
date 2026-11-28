#include "opencl_plan.h"

// Large output patches repay the cooperative loads when enough threads have work.
// For a small or narrow output, reuse an earlier kernel with a smaller footprint.
Variant combined_variant(Shape s) {
    double work = (double)s.m * s.n * s.k;
    if (work < 32.0 * 32 * 32) {
        return DIRECT;
    }
    if (work < 128.0 * 128 * 128 || s.m < 32 || s.n < 32 || s.k < 16 || (s.m < 128 && s.n < 512)) {
        return REGISTER_TILE;
    }

    if (s.m >= 128 && s.m < 512 && s.n >= 128 && s.n < 512 && s.m * s.n >= 256 * 256 &&
        s.k >= 128) {
        return COMBINED_64;
    }
    return COMBINED_32;
}
