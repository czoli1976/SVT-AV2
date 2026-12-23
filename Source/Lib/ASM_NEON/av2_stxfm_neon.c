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

#include "av2/common/av2_txfm.h"

// Inverse secondary transform. One broadcast source per kernel row.
// Round matches this -O3 build: logical shift of wrapped (sum + 64) or (64 - sum).

_Static_assert(IST_4x4_WIDTH == 16 && IST_4x4_HEIGHT == 8, "4x4 secondary shape");
_Static_assert(IST_8x8_WIDTH == 48 && IST_8x8_HEIGHT == 32, "8x8 secondary shape");
_Static_assert(IST_8x8_HEIGHT_RED == 20 && IST_ADST_NZ_CNT == 20, "reduced secondary height");

static inline int32x4_t round7_clamp(int32x4_t sum, int32x4_t minv, int32x4_t maxv) {
    const int32x4_t  bias    = vdupq_n_s32(64);
    const uint32x4_t pos     = vshrq_n_u32(vreinterpretq_u32_s32(vaddq_s32(sum, bias)), 7);
    const uint32x4_t nsh     = vshrq_n_u32(vreinterpretq_u32_s32(vsubq_s32(bias, sum)), 7);
    const int32x4_t  nval    = vnegq_s32(vreinterpretq_s32_u32(nsh));
    const uint32x4_t neg     = vcltq_s32(sum, vdupq_n_s32(0));
    const int32x4_t  rounded = vbslq_s32(neg, nval, vreinterpretq_s32_u32(pos));
    return vmaxq_s32(vminq_s32(rounded, maxv), minv);
}

static inline void inv_w16(const int32_t* k, const int32_t* src, int32_t* dst, int height, int32x4_t minv,
                           int32x4_t maxv) {
    int32x4_t a0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0);
    for (int row = 0; row < height; ++row) {
        const int32x4_t   s = vdupq_n_s32(src[row]);
        const int32x4x4_t p = vld1q_s32_x4(k + row * 16);
        a0                  = vmlaq_s32(a0, s, p.val[0]);
        a1                  = vmlaq_s32(a1, s, p.val[1]);
        a2                  = vmlaq_s32(a2, s, p.val[2]);
        a3                  = vmlaq_s32(a3, s, p.val[3]);
    }
    int32x4x4_t o;
    o.val[0] = round7_clamp(a0, minv, maxv);
    o.val[1] = round7_clamp(a1, minv, maxv);
    o.val[2] = round7_clamp(a2, minv, maxv);
    o.val[3] = round7_clamp(a3, minv, maxv);
    vst1q_s32_x4(dst, o);
}

static inline void inv_w48(const int32_t* k, const int32_t* src, int32_t* dst, int height, int32x4_t minv,
                           int32x4_t maxv) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
    int32x4_t a8 = vdupq_n_s32(0), a9 = vdupq_n_s32(0), a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0);
    for (int row = 0; row < height; ++row) {
        const int32x4_t   s  = vdupq_n_s32(src[row]);
        const int32_t*    kr = k + row * 48;
        const int32x4x4_t p0 = vld1q_s32_x4(kr);
        const int32x4x4_t p1 = vld1q_s32_x4(kr + 16);
        const int32x4x4_t p2 = vld1q_s32_x4(kr + 32);
        a0                   = vmlaq_s32(a0, s, p0.val[0]);
        a1                   = vmlaq_s32(a1, s, p0.val[1]);
        a2                   = vmlaq_s32(a2, s, p0.val[2]);
        a3                   = vmlaq_s32(a3, s, p0.val[3]);
        a4                   = vmlaq_s32(a4, s, p1.val[0]);
        a5                   = vmlaq_s32(a5, s, p1.val[1]);
        a6                   = vmlaq_s32(a6, s, p1.val[2]);
        a7                   = vmlaq_s32(a7, s, p1.val[3]);
        a8                   = vmlaq_s32(a8, s, p2.val[0]);
        a9                   = vmlaq_s32(a9, s, p2.val[1]);
        a10                  = vmlaq_s32(a10, s, p2.val[2]);
        a11                  = vmlaq_s32(a11, s, p2.val[3]);
    }
    int32x4x4_t o0, o1, o2;
    o0.val[0] = round7_clamp(a0, minv, maxv);
    o0.val[1] = round7_clamp(a1, minv, maxv);
    o0.val[2] = round7_clamp(a2, minv, maxv);
    o0.val[3] = round7_clamp(a3, minv, maxv);
    o1.val[0] = round7_clamp(a4, minv, maxv);
    o1.val[1] = round7_clamp(a5, minv, maxv);
    o1.val[2] = round7_clamp(a6, minv, maxv);
    o1.val[3] = round7_clamp(a7, minv, maxv);
    o2.val[0] = round7_clamp(a8, minv, maxv);
    o2.val[1] = round7_clamp(a9, minv, maxv);
    o2.val[2] = round7_clamp(a10, minv, maxv);
    o2.val[3] = round7_clamp(a11, minv, maxv);
    vst1q_s32_x4(dst, o0);
    vst1q_s32_x4(dst + 16, o1);
    vst1q_s32_x4(dst + 32, o2);
}

static void stxfm_shape(int size, int* height, int* width) {
    if (size == 0) {
        *height = IST_4x4_HEIGHT;
        *width  = IST_4x4_WIDTH;
    } else {
        *height = (size == 1) ? IST_8x8_HEIGHT_RED : ((size == 3) ? IST_ADST_NZ_CNT : IST_8x8_HEIGHT);
        *width  = IST_8x8_WIDTH;
    }
}

void inv_stxfm_neon(tran_low_t* src, tran_low_t* dst, const PREDICTION_MODE mode, const uint8_t stx_idx, const int size,
                    const int bd) {
    assert(stx_idx < 4);
    int height, width;
    stxfm_shape(size, &height, &width);
    const int32_t*  kernel = (size == 0) ? ist_4x4_kernel_int32[mode][stx_idx][0]
                                         : ist_8x8_kernel_int32[mode][stx_idx][0];
    const int32_t   lim    = 1 << (bd + 7);
    const int32x4_t minv   = vdupq_n_s32(-lim);
    const int32x4_t maxv   = vdupq_n_s32(lim - 1);
    if (width == 16) {
        inv_w16(kernel, src, dst, height, minv, maxv);
    } else {
        inv_w48(kernel, src, dst, height, minv, maxv);
    }
}
