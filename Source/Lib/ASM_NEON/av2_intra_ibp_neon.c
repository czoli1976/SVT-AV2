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

static void ibp_span(uint8_t* dst, const uint8_t* second, const uint8_t* w, int bw) {
    int c = 0;
    for (; c + 16 <= bw; c += 16) {
        vst1q_u8(dst + c, ibp_blend16(vld1q_u8(dst + c), vld1q_u8(second + c), vld1q_u8(w + c)));
    }
    if (c + 8 <= bw) {
        vst1_u8(dst + c, ibp_blend8(vld1_u8(dst + c), vld1_u8(second + c), vld1_u8(w + c)));
        c += 8;
    }
    if (c < bw) {
        uint32_t da, db, dw;
        memcpy(&da, dst + c, 4);
        memcpy(&db, second + c, 4);
        memcpy(&dw, w + c, 4);
        const uint8x8_t out  = ibp_blend8(vcreate_u8(da), vcreate_u8(db), vcreate_u8(dw));
        const uint32_t  bits = (uint32_t)vget_lane_u64(vreinterpret_u64_u8(out), 0);
        memcpy(dst + c, &bits, 4);
    }
}

static void ibp_rows(const uint8_t* plane, int z3, uint8_t* dst, ptrdiff_t stride, uint8_t* second,
                     ptrdiff_t second_stride, int bw, int height) {
    const int row_shift = height >> (IBP_WEIGHT_SIZE_LOG2 + 1);
    const int col_shift = bw >> (IBP_WEIGHT_SIZE_LOG2 + 1);
    const int row_rep   = 1 << row_shift;
    const int groups    = height >> row_shift;
    const int nweights  = col_shift ? IBP_WEIGHT_SIZE : bw;
    uint8_t   raw[16];
    uint8_t   expanded[64];

    for (int g = 0; g < groups; ++g) {
        if (z3) {
            for (int i = 0; i < nweights; ++i) {
                raw[i] = plane[i * IBP_WEIGHT_SIZE + g];
            }
        } else {
            memcpy(raw, plane + g * IBP_WEIGHT_SIZE, (size_t)nweights);
        }
        const uint8_t* wrow = raw;
        if (col_shift) {
            const int rep = 1 << col_shift;
            for (int i = 0; i < IBP_WEIGHT_SIZE; ++i) {
                memset(expanded + i * rep, raw[i], (size_t)rep);
            }
            wrow = expanded;
        }
        for (int r = 0; r < row_rep; ++r) {
            ibp_span(dst, second, wrow, bw);
            dst += stride;
            second += second_stride;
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
