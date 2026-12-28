/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <arm_neon.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include "common_dsp_rtcd.h"
#include "recon_intra.h"
#include "mem_neon.h"
#include "transpose_neon.h"

// Rows of the temporary blocks: 64 pixels plus the overshoot of a 16-pixel store.
#define TMP_STRIDE 80

typedef struct IdifFilter {
    uint8x16_t f0, f1, f2, f3;
} IdifFilter;

// In av2_dr_interp_filter[] the two outer taps are never positive and the two inner taps never negative.
static inline IdifFilter load_idif_filter(int shift) {
    const int16_t* f = av2_dr_interp_filter[shift];
    assert(f[0] <= 0 && f[1] >= 0 && f[2] >= 0 && f[3] <= 0);
    const uint8x16_t abs    = vreinterpretq_u8_s16(vabsq_s16(vcombine_s16(vld1_s16(f), vdup_n_s16(0))));
    const IdifFilter filter = {vdupq_laneq_u8(abs, 0),
                               vdupq_laneq_u8(abs, 2),
                               vdupq_laneq_u8(abs, 4),
                               vdupq_laneq_u8(abs, 6)};
    return filter;
}

// The positive and negative parts each fit in 16 unsigned bits, their signed sum does not.
static inline uint8x8_t idif_8(const uint8_t* ref, const IdifFilter* f) {
    const uint16x8_t pos = vmlal_u8(vmull_u8(vld1_u8(ref), vget_low_u8(f->f1)), vld1_u8(ref + 1), vget_low_u8(f->f2));
    const uint16x8_t neg = vmlal_u8(
        vmull_u8(vld1_u8(ref - 1), vget_low_u8(f->f0)), vld1_u8(ref + 2), vget_low_u8(f->f3));
    return vqrshrn_n_u16(vqsubq_u16(pos, neg), POWER_DR_INTERP_FILTER);
}

static inline uint8x16_t idif_16(const uint8_t* ref, const IdifFilter* f) {
    const uint8x16_t r0     = vld1q_u8(ref - 1);
    const uint8x16_t r1     = vld1q_u8(ref);
    const uint8x16_t r2     = vld1q_u8(ref + 1);
    const uint8x16_t r3     = vld1q_u8(ref + 2);
    const uint16x8_t pos_lo = vmlal_u8(
        vmull_u8(vget_low_u8(r1), vget_low_u8(f->f1)), vget_low_u8(r2), vget_low_u8(f->f2));
    const uint16x8_t neg_lo = vmlal_u8(
        vmull_u8(vget_low_u8(r0), vget_low_u8(f->f0)), vget_low_u8(r3), vget_low_u8(f->f3));
    const uint16x8_t pos_hi = vmlal_high_u8(vmull_high_u8(r1, f->f1), r2, f->f2);
    const uint16x8_t neg_hi = vmlal_high_u8(vmull_high_u8(r0, f->f0), r3, f->f3);
    const uint8x8_t  lo     = vqrshrn_n_u16(vqsubq_u16(pos_lo, neg_lo), POWER_DR_INTERP_FILTER);
    return vqrshrn_high_n_u16(lo, vqsubq_u16(pos_hi, neg_hi), POWER_DR_INTERP_FILTER);
}

// Writes w pixels exactly: 4, 8 or a multiple of 16.
static inline void copy_row(uint8_t* dst, const uint8_t* src, int w) {
    if (w == 4) {
        memcpy(dst, src, 4);
    } else if (w == 8) {
        memcpy(dst, src, 8);
    } else {
        for (int c = 0; c < w; c += 16) {
            vst1q_u8(dst + c, vld1q_u8(src + c));
        }
    }
}

// Transposes a block of w x h pixels to h x w.
static void transpose_block(const uint8_t* src, ptrdiff_t src_stride, uint8_t* dst, ptrdiff_t dst_stride, int w,
                            int h) {
    if (w >= 8 && h >= 8) {
        for (int r = 0; r < h; r += 8) {
            for (int c = 0; c < w; c += 8) {
                const uint8_t* s = src + r * src_stride + c;
                uint8_t*       d = dst + c * dst_stride + r;
                uint8x8_t      a[8];
                for (int i = 0; i < 8; i++) {
                    a[i] = vld1_u8(s + i * src_stride);
                }
                transpose_elems_inplace_u8_8x8(&a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7]);
                for (int i = 0; i < 8; i++) {
                    vst1_u8(d + i * dst_stride, a[i]);
                }
            }
        }
        return;
    }
    static const uint8_t idx[16] = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    const uint8x16_t     tbl     = vld1q_u8(idx);
    for (int r = 0; r < h; r += 4) {
        for (int c = 0; c < w; c += 4) {
            const uint8_t* s = src + r * src_stride + c;
            uint8_t*       d = dst + c * dst_stride + r;
            uint8_t        t[16];
            for (int i = 0; i < 4; i++) {
                memcpy(t + 4 * i, s + i * src_stride, 4);
            }
            vst1q_u8(t, vqtbl1q_u8(vld1q_u8(t), tbl));
            for (int i = 0; i < 4; i++) {
                memcpy(d + i * dst_stride, t + 4 * i, 4);
            }
        }
    }
}

// Zone 1. Zone 3 is the same with the left column as the reference and the output transposed.
static void idif_z1(uint8_t* dst, ptrdiff_t stride, int bw, int bh, const uint8_t* above, int dx, int mrl_index) {
    const int max_base_x = (bw + bh) - 1 + (mrl_index << 1);

    // Extend the reference with above[max_base_x], the prediction past max_base_x
    uint8_t buf[1 + (2 * 64 + 6) + 64 + 32];
    assert(1 + max_base_x + bw + 18 <= (int)sizeof(buf));
    memcpy(buf, above - 1, max_base_x + 2);
    memset(buf + max_base_x + 2, above[max_base_x], bw + 17);
    const uint8_t* ref = buf + 1;

    int x = dx * (1 + mrl_index);
    for (int r = 0; r < bh; ++r, dst += stride, x += dx) {
        const int base  = x >> 6;
        const int shift = (x & 0x3F) >> 1;
        if (base > max_base_x) {
            for (; r < bh; ++r, dst += stride) {
                memset(dst, above[max_base_x], bw);
            }
            return;
        }
        if (shift == 0) {
            copy_row(dst, ref + base, bw);
            continue;
        }
        const IdifFilter f = load_idif_filter(shift);
        if (bw == 4) {
            store_u8_4x1(dst, idif_8(ref + base, &f));
        } else if (bw == 8) {
            vst1_u8(dst, idif_8(ref + base, &f));
        } else {
            for (int c = 0; c < bw; c += 16) {
                vst1q_u8(dst + c, idif_16(ref + base + c, &f));
            }
        }
    }
}

void av2_dr_prediction_z1_idif_neon(uint8_t* dst, ptrdiff_t stride, int bw, int bh, const uint8_t* above,
                                    const uint8_t* left, int dx, int dy, int mrl_index) {
    (void)left;
    (void)dy;
    assert(dy == 1);
    assert(dx > 0);
    idif_z1(dst, stride, bw, bh, above, dx, mrl_index);
}

void av2_dr_prediction_z3_idif_neon(uint8_t* dst, ptrdiff_t stride, int bw, int bh, const uint8_t* above,
                                    const uint8_t* left, int dx, int dy, int mrl_index) {
    (void)above;
    (void)dx;
    assert(dx == 1);
    assert(dy > 0);
    uint8_t tmp[64 * 64];
    idif_z1(tmp, bh, bh, bw, left, dy, mrl_index);
    transpose_block(tmp, bh, dst, stride, bh, bw);
}

// Reads up to 16 pixels past above[bw - 1] and left[bh - 1].
void av2_dr_prediction_z2_idif_neon(uint8_t* dst, ptrdiff_t stride, int bw, int bh, const uint8_t* above,
                                    const uint8_t* left, int dx, int dy, int mrl_index) {
    assert(dx > 0);
    assert(dy > 0);
    const int min_base_x = -1 - mrl_index;

    // Row r is predicted from the left column up to column first_above[r], then from the above row
    int first_above[64];
    for (int r = 0; r < bh; ++r) {
        const int base = (-(r + 1 + mrl_index) * dx) >> 6;
        first_above[r] = clamp(min_base_x - base, 0, bw);
    }

    uint8_t   pred[64 * TMP_STRIDE];
    const int left_cols = first_above[bh - 1];
    if (left_cols > 0) {
        // The position moves by one pixel per row, so each column has a single filter.
        uint8_t cols[64 * TMP_STRIDE];
        for (int c = 0, r0 = 0; c < left_cols; ++c) {
            while (first_above[r0] <= c) {
                ++r0;
            }
            const int        y   = -(c + 1 + mrl_index) * dy;
            const uint8_t*   ref = left + (y >> 6);
            const IdifFilter f   = load_idif_filter((y & 0x3F) >> 1);
            uint8_t*         col = cols + c * TMP_STRIDE;
            if (bh - r0 <= 8) {
                vst1_u8(col + r0, idif_8(ref + r0, &f));
            } else {
                for (int r = r0; r < bh; r += 16) {
                    vst1q_u8(col + r, idif_16(ref + r, &f));
                }
            }
        }
        const int align = (bw >= 8 && bh >= 8) ? 7 : 3;
        transpose_block(cols, TMP_STRIDE, pred, TMP_STRIDE, bh, (left_cols + align) & ~align);
    }

    for (int r = 0; r < bh; ++r, dst += stride) {
        uint8_t*  row = pred + r * TMP_STRIDE;
        const int c0  = first_above[r];
        if (c0 < bw) {
            const int        x   = -(r + 1 + mrl_index) * dx;
            const uint8_t*   ref = above + (x >> 6);
            const IdifFilter f   = load_idif_filter((x & 0x3F) >> 1);
            if (bw - c0 <= 8) {
                vst1_u8(row + c0, idif_8(ref + c0, &f));
            } else {
                for (int c = c0; c < bw; c += 16) {
                    vst1q_u8(row + c, idif_16(ref + c, &f));
                }
            }
        }
        copy_row(dst, row, bw);
    }
}
