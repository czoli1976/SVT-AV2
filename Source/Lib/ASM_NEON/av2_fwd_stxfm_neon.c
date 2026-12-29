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
#include <string.h>
#include "config/av2_rtcd.h"

#include "av2/common/av2_txfm.h"

// Dot products of a 16-bit kernel row with 16-bit input, n is a multiple of 16
static INLINE int32x4_t fwd_dot(const int16_t* k, const int16_t* s, int n) {
    int32x4_t a = vdupq_n_s32(0), b = a, c = a, d = a;
    for (int i = 0; i < n; i += 16) {
        const int16x8_t k0 = vld1q_s16(k + i), k1 = vld1q_s16(k + i + 8);
        const int16x8_t s0 = vld1q_s16(s + i), s1 = vld1q_s16(s + i + 8);
        a                  = vmlal_s16(a, vget_low_s16(k0), vget_low_s16(s0));
        b                  = vmlal_s16(b, vget_high_s16(k0), vget_high_s16(s0));
        c                  = vmlal_s16(c, vget_low_s16(k1), vget_low_s16(s1));
        d                  = vmlal_s16(d, vget_high_s16(k1), vget_high_s16(s1));
    }
    return vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d));
}

void fwd_stxfm_neon(tran_low_t* src, tran_low_t* dst, const PREDICTION_MODE mode, const uint8_t stx_idx, const int size,
                    const int bd) {
    const int      width  = size == 0 ? IST_4x4_WIDTH : IST_8x8_WIDTH;
    const int      height = size == 0 ? IST_4x4_HEIGHT
             : size == 1              ? IST_8x8_HEIGHT_RED
             : size == 3              ? IST_ADST_NZ_CNT
                                      : IST_8x8_HEIGHT;
    const int16_t* kernel = size == 0 ? ist_4x4_kernel[mode][stx_idx][0] : ist_8x8_kernel[mode][stx_idx][0];
    int16_t        s[IST_8x8_WIDTH];
    int16x8_t      any = vdupq_n_s16(0);
    // The input fits in 16 bits, except for extreme high bit depth residuals
    int32x4_t bad = vdupq_n_s32(0);
    for (int i = 0; i < width; i += 8) {
        const int32x4_t lo = vld1q_s32(src + i), hi = vld1q_s32(src + i + 4);
        const int16x8_t n = vcombine_s16(vmovn_s32(lo), vmovn_s32(hi));
        bad               = vorrq_s32(bad, veorq_s32(lo, vmovl_s16(vget_low_s16(n))));
        bad               = vorrq_s32(bad, veorq_s32(hi, vmovl_s16(vget_high_s16(n))));
        any               = vorrq_s16(any, n);
        vst1q_s16(s + i, n);
    }
    if (vmaxvq_u32(vreinterpretq_u32_s32(bad))) {
        fwd_stxfm_c(src, dst, mode, stx_idx, size, bd);
        return;
    }
    if (!vmaxvq_u16(vreinterpretq_u16_s16(any))) {
        memset(dst, 0, height * sizeof(*dst));
        return;
    }
    const int32_t   lim  = 1 << (bd + 7);
    const int32x4_t minv = vdupq_n_s32(-lim);
    const int32x4_t maxv = vdupq_n_s32(lim - 1);
    for (int j = 0; j < height; j += 4, kernel += 4 * width) {
        const int32x4_t r0 = fwd_dot(kernel, s, width);
        const int32x4_t r1 = fwd_dot(kernel + width, s, width);
        const int32x4_t r2 = fwd_dot(kernel + 2 * width, s, width);
        const int32x4_t r3 = fwd_dot(kernel + 3 * width, s, width);
        const int32x4_t v  = vpaddq_s32(vpaddq_s32(r0, r1), vpaddq_s32(r2, r3));
        // Round half away from zero: -1 for the negative values before the rounding shift
        const int32x4_t r = vrshrq_n_s32(vaddq_s32(v, vshrq_n_s32(v, 31)), 7);
        vst1q_s32(dst + j, vminq_s32(vmaxq_s32(r, minv), maxv));
    }
}
