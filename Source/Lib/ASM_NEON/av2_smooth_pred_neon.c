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

#include "common_dsp_rtcd.h"
#include "mem_neon.h"

// Rounded shifts are done as (x * scale + 128) >> 8. The 16-bit products can wrap: the result is used modulo 256.

// All weights are zero from this position on.
#define SMOOTH_WEIGHTS 16

// 32 >> min(6, (2 * i) >> scale)
static const uint8_t smooth_weights[3][64] = {
    {32, 8, 2},
    {32, 16, 8, 4, 2, 1},
    {32, 32, 16, 16, 8, 8, 4, 4, 2, 2, 1, 1},
};

static AOM_FORCE_INLINE uint8x8_t mul_shift8(uint16x8_t a, uint16x8_t b) {
    return vrshrn_n_u16(vmulq_u16(a, b), 8);
}

// Moves edge towards pred: pred + (((edge - pred) * weight + 32) >> 6), with weight already times 4.
static AOM_FORCE_INLINE uint8x8_t pull(uint8x8_t pred, uint8x8_t edge, uint16x8_t weight) {
    return vadd_u8(pred, mul_shift8(vsubl_u8(edge, pred), weight));
}

static AOM_FORCE_INLINE void smooth_neon(uint8_t* dst, ptrdiff_t stride, const uint8_t* above, const uint8_t* left,
                                         int wl2, int hl2, int use_v, int use_h) {
    const int       w = 1 << wl2, h = 1 << hl2;
    const uint8_t*  weights = smooth_weights[(wl2 + hl2 - 4 + 2) >> 2];
    const uint8x8_t bottom  = vdup_n_u8(left[h]);
    const uint8x8_t right   = vdup_n_u8(above[w]);

    uint8x8_t  top[8];
    uint16x8_t top_diff[8], x_scale[8], x_weight[8];
    for (int x = 0; x < w; x += 8) {
        static const uint16_t ramp[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const int             i       = x >> 3;
        top[i]                        = w == 4 ? load_u8_4x1(above) : vld1_u8(above + x);
        top_diff[i]                   = vsubl_u8(top[i], bottom);
        x_scale[i]  = vshlq_u16(vsubq_u16(vdupq_n_u16(w - 1 - x), vld1q_u16(ramp)), vdupq_n_s16(8 - wl2));
        x_weight[i] = vshll_n_u8(vld1_u8(weights + x), 2);
    }

    for (int y = 0; y < h; y++) {
        const uint8x8_t  l        = vdup_n_u8(left[y]);
        const uint16x8_t l_diff   = vsubl_u8(l, right);
        const uint16x8_t y_scale  = vdupq_n_u16((h - 1 - y) << (8 - hl2));
        const uint16x8_t y_weight = vdupq_n_u16(weights[y] << 2);
        for (int x = 0; x < w; x += 8) {
            const int i = x >> 3;
            uint8x8_t v = bottom, r = right;
            if (use_v) {
                v = vadd_u8(bottom, mul_shift8(top_diff[i], y_scale));
                if (y < SMOOTH_WEIGHTS) {
                    v = pull(v, top[i], y_weight);
                }
            }
            if (use_h) {
                r = vadd_u8(right, mul_shift8(l_diff, x_scale[i]));
                if (x < SMOOTH_WEIGHTS) {
                    r = pull(r, l, x_weight[i]);
                }
            }
            const uint8x8_t pred = use_v && use_h ? vrhadd_u8(v, r) : use_v ? v : r;
            if (w == 4) {
                store_u8_4x1(dst, pred);
            } else {
                vst1_u8(dst + x, pred);
            }
        }
        dst += stride;
    }
}

#define SMOOTH_NEON(w, h, wl2, hl2)                                                    \
    void avm_smooth_predictor_##w##x##h##_neon(                                        \
        uint8_t* dst, ptrdiff_t y_stride, const uint8_t* above, const uint8_t* left) { \
        smooth_neon(dst, y_stride, above, left, wl2, hl2, 1, 1);                       \
    }                                                                                  \
    void avm_smooth_v_predictor_##w##x##h##_neon(                                      \
        uint8_t* dst, ptrdiff_t y_stride, const uint8_t* above, const uint8_t* left) { \
        smooth_neon(dst, y_stride, above, left, wl2, hl2, 1, 0);                       \
    }                                                                                  \
    void avm_smooth_h_predictor_##w##x##h##_neon(                                      \
        uint8_t* dst, ptrdiff_t y_stride, const uint8_t* above, const uint8_t* left) { \
        smooth_neon(dst, y_stride, above, left, wl2, hl2, 0, 1);                       \
    }

SMOOTH_NEON(4, 4, 2, 2)
SMOOTH_NEON(4, 8, 2, 3)
SMOOTH_NEON(4, 16, 2, 4)
SMOOTH_NEON(4, 32, 2, 5)
SMOOTH_NEON(4, 64, 2, 6)
SMOOTH_NEON(8, 4, 3, 2)
SMOOTH_NEON(8, 8, 3, 3)
SMOOTH_NEON(8, 16, 3, 4)
SMOOTH_NEON(8, 32, 3, 5)
SMOOTH_NEON(8, 64, 3, 6)
SMOOTH_NEON(16, 4, 4, 2)
SMOOTH_NEON(16, 8, 4, 3)
SMOOTH_NEON(16, 16, 4, 4)
SMOOTH_NEON(16, 32, 4, 5)
SMOOTH_NEON(16, 64, 4, 6)
SMOOTH_NEON(32, 4, 5, 2)
SMOOTH_NEON(32, 8, 5, 3)
SMOOTH_NEON(32, 16, 5, 4)
SMOOTH_NEON(32, 32, 5, 5)
SMOOTH_NEON(32, 64, 5, 6)
SMOOTH_NEON(64, 4, 6, 2)
SMOOTH_NEON(64, 8, 6, 3)
SMOOTH_NEON(64, 16, 6, 4)
SMOOTH_NEON(64, 32, 6, 5)
SMOOTH_NEON(64, 64, 6, 6)
