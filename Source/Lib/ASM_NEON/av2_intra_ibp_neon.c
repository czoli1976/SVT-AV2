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
#include <stdint.h>
#include <string.h>

#include "common_dsp_rtcd.h"

// 8-bit IBP blend: (dst * w + second * (128 - w) + 64) >> 7, w in 0..128.
// Weights are bytes [mode][row][col] from init_ibp_info(). z3 reads a column.

static inline uint8x16_t ibp_blend16(uint8x16_t a, uint8x16_t b, uint8x16_t w) {
    const uint8x16_t inv = vsubq_u8(vdupq_n_u8(IBP_WEIGHT_MAX), w);
    uint16x8_t       lo  = vmull_u8(vget_low_u8(w), vget_low_u8(a));
    uint16x8_t       hi  = vmull_u8(vget_high_u8(w), vget_high_u8(a));
    lo                   = vmlal_u8(lo, vget_low_u8(inv), vget_low_u8(b));
    hi                   = vmlal_u8(hi, vget_high_u8(inv), vget_high_u8(b));
    return vcombine_u8(vrshrn_n_u16(lo, IBP_WEIGHT_SHIFT), vrshrn_n_u16(hi, IBP_WEIGHT_SHIFT));
}

static inline uint8x8_t ibp_blend8(uint8x8_t a, uint8x8_t b, uint8x8_t w) {
    const uint8x8_t inv = vsub_u8(vdup_n_u8(IBP_WEIGHT_MAX), w);
    uint16x8_t      acc = vmull_u8(w, a);
    acc                 = vmlal_u8(acc, inv, b);
    return vrshrn_n_u16(acc, IBP_WEIGHT_SHIFT);
}

// Transposes the 16x16 weights
static inline void transpose_weights(const uint8_t* src, uint8_t* dst) {
    uint8x16_t a[16], b[16];
    for (int i = 0; i < 16; ++i) {
        a[i] = vld1q_u8(src + 16 * i);
    }
    // Four perfect shuffles of the rows
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < 8; ++i) {
            b[2 * i]     = vzip1q_u8(a[i], a[i + 8]);
            b[2 * i + 1] = vzip2q_u8(a[i], a[i + 8]);
        }
        for (int i = 0; i < 8; ++i) {
            a[2 * i]     = vzip1q_u8(b[i], b[i + 8]);
            a[2 * i + 1] = vzip2q_u8(b[i], b[i + 8]);
        }
    }
    for (int i = 0; i < 16; ++i) {
        vst1q_u8(dst + 16 * i, a[i]);
    }
}

static void ibp_rows(const uint8_t* plane, int z3, uint8_t* dst, ptrdiff_t stride, uint8_t* second,
                     ptrdiff_t second_stride, int bw, int height) {
    static const uint8_t ramp[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const int            row_rep  = 1 << (height >> (IBP_WEIGHT_SIZE_LOG2 + 1));
    const int            groups   = height / row_rep;
    uint8_t              transposed[IBP_WEIGHT_SIZE * IBP_WEIGHT_SIZE];
    if (z3) {
        transpose_weights(plane, transposed);
        plane = transposed;
    }

    if (bw < 16) {
        for (int g = 0; g < groups; ++g, plane += IBP_WEIGHT_SIZE) {
            const uint8x8_t w = vld1_u8(plane);
            for (int r = 0; r < row_rep; ++r, dst += stride, second += second_stride) {
                if (bw == 8) {
                    vst1_u8(dst, ibp_blend8(vld1_u8(dst), vld1_u8(second), w));
                } else {
                    uint32_t a, b;
                    memcpy(&a, dst, 4);
                    memcpy(&b, second, 4);
                    const uint8x8_t out = ibp_blend8(vcreate_u8(a), vcreate_u8(b), w);
                    a                   = vget_lane_u32(vreinterpret_u32_u8(out), 0);
                    memcpy(dst, &a, 4);
                }
            }
        }
        return;
    }

    // Each weight is used for 1, 2 or 4 columns
    const int        vecs  = bw / 16;
    const int        shift = vecs >> 1;
    const uint8x16_t first = vshlq_u8(vld1q_u8(ramp), vdupq_n_s8((int8_t)-shift));
    for (int g = 0; g < groups; ++g, plane += IBP_WEIGHT_SIZE) {
        const uint8x16_t raw = vld1q_u8(plane);
        uint8x16_t       w[4];
        for (int v = 0; v < vecs; ++v) {
            w[v] = vqtbl1q_u8(raw, vaddq_u8(first, vdupq_n_u8((uint8_t)(v * (16 >> shift)))));
        }
        for (int r = 0; r < row_rep; ++r, dst += stride, second += second_stride) {
            for (int v = 0; v < vecs; ++v) {
                vst1q_u8(dst + 16 * v, ibp_blend16(vld1q_u8(dst + 16 * v), vld1q_u8(second + 16 * v), w[v]));
            }
        }
    }
}

void ibp_dr_prediction_z1_lbd_neon(const IbpWeightsType weights[][IBP_WEIGHT_SIZE][IBP_WEIGHT_SIZE], int mode_idx,
                                   uint8_t* dst, ptrdiff_t stride, uint8_t* second_pred, ptrdiff_t second_stride,
                                   int bw, int bh) {
    ibp_rows(&weights[mode_idx][0][0], 0, dst, stride, second_pred, second_stride, bw, bh);
}

void ibp_dr_prediction_z3_lbd_neon(const IbpWeightsType weights[][IBP_WEIGHT_SIZE][IBP_WEIGHT_SIZE], int mode_idx,
                                   uint8_t* dst, ptrdiff_t stride, uint8_t* second_pred, ptrdiff_t second_stride,
                                   int bw, int bh) {
    ibp_rows(&weights[mode_idx][0][0], 1, dst, stride, second_pred, second_stride, bw, bh);
}
