/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */
// NEON CDEF SIMD kernel.
#include <arm_neon.h>
#include "av2/common/cdef_block.h"
#include "common_dsp_rtcd.h" // av2_cdef_find_dir dispatch pointer
#include "avm_dsp/avm_simd.h"
#include "mem_neon.h"
#define SIMD_FUNC(name) name##_neon
#include "av2/common/cdef_block_simd.h"
#include "cdef_block_neon.h"

static inline int16x8_t constrain16x8(int16x8_t a, int16x8_t b, int threshold, int adjdamp) {
    const uint16x8_t abs_diff = vreinterpretq_u16_s16(vabdq_s16(a, b));

    const uint16x8_t shift_abs_diff     = vshlq_u16(abs_diff, vdupq_n_s16((int16_t)-adjdamp));
    const uint16x8_t thr_shift_abs_diff = vqsubq_u16(vdupq_n_u16((uint16_t)threshold), shift_abs_diff);
    const int16x8_t  constrained        = vreinterpretq_s16_u16(vminq_u16(abs_diff, thr_shift_abs_diff));
    const int16x8_t  diff               = vsubq_s16(a, b);

    return vmaxq_s16(vnegq_s16(constrained), vminq_s16(diff, constrained));
}

void av2_cdef_filter_16_0_neon(uint16_t* const dst16, int dstride, const uint16_t* in, int pri_strength,
                               int sec_strength, int dir, int pri_damping, int sec_damping, int coeff_shift,
                               int block_width, int block_height) {
    if (block_width == 8) {
        filter_block_8xh(dst16,
                         dstride,
                         in,
                         pri_strength,
                         sec_strength,
                         dir,
                         pri_damping,
                         sec_damping,
                         coeff_shift,
                         block_height,
                         /*enable_primary=*/1,
                         /*enable_secondary=*/1);

    } else {
        filter_block_4xh(dst16,
                         dstride,
                         in,
                         pri_strength,
                         sec_strength,
                         dir,
                         pri_damping,
                         sec_damping,
                         coeff_shift,
                         block_height,
                         /*enable_primary=*/1,
                         /*enable_secondary=*/1);
    }
}

// The border sentinel fills whole rows and columns outside the picture, so one pixel per side tells if the block and the
// two pixels around it hold real 8-bit samples only.
static inline bool cdef_has_no_border(const uint16_t* in, int width, int height) {
    return in[-2 * CDEF_BSTRIDE] != CDEF_VERY_LARGE && in[(height + 1) * CDEF_BSTRIDE] != CDEF_VERY_LARGE &&
        in[-2] != CDEF_VERY_LARGE && in[width + 1] != CDEF_VERY_LARGE;
}

// Load 16 samples (2 rows of 8 or 4 rows of 4) stored as 16 bits, all of them below 256, into bytes.
static AOM_FORCE_INLINE uint8x16_t load_cdef_u8x16(const uint16_t* in, int width) {
    if (width == 8) {
        return vcombine_u8(vmovn_u16(vld1q_u16(in)), vmovn_u16(vld1q_u16(in + CDEF_BSTRIDE)));
    }
    return vcombine_u8(vmovn_u16(load_u16_4x2(in, CDEF_BSTRIDE)),
                       vmovn_u16(load_u16_4x2(in + 2 * CDEF_BSTRIDE, CDEF_BSTRIDE)));
}

// constrain(a - x) + constrain(b - x). Each term is within the strength (at most 15), so the sum fits in 8 bits.
static AOM_FORCE_INLINE int8x16_t constrain_pair_u8(uint8x16_t a, uint8x16_t b, uint8x16_t x, uint8x16_t strength,
                                                    int8x16_t neg_shift) {
    const uint8x16_t diff_a = vabdq_u8(a, x);
    const uint8x16_t diff_b = vabdq_u8(b, x);
    const int8x16_t  mag_a  = vreinterpretq_s8_u8(vminq_u8(diff_a, vqsubq_u8(strength, vshlq_u8(diff_a, neg_shift))));
    const int8x16_t  mag_b  = vreinterpretq_s8_u8(vminq_u8(diff_b, vqsubq_u8(strength, vshlq_u8(diff_b, neg_shift))));
    // All ones where the difference is negative: (mag ^ sign) - sign negates
    const int8x16_t sign_a = vreinterpretq_s8_u8(vcltq_u8(a, x));
    const int8x16_t sign_b = vreinterpretq_s8_u8(vcltq_u8(b, x));
    return vaddq_s8(vsubq_s8(veorq_s8(mag_a, sign_a), sign_a), vsubq_s8(veorq_s8(mag_b, sign_b), sign_b));
}

// Primary-only filter of 8-bit samples, 16 at a time, without leaving 8-bit lanes.
static AOM_FORCE_INLINE void filter_block_primary_u8(uint16_t* dst, int dstride, const uint16_t* in, int pri_strength,
                                                     int dir, int pri_damping, int width, int height) {
    const int        d0        = av2_cdef_directions[dir][0];
    const int        d1        = av2_cdef_directions[dir][1];
    const uint8x16_t strength  = vdupq_n_u8((uint8_t)pri_strength);
    const int8x16_t  neg_shift = vdupq_n_s8((int8_t)-AVMMAX(0, pri_damping - get_msb(pri_strength)));
    const bool       taps_3_3  = pri_strength & 1;
    const int        rows      = width == 8 ? 2 : 4;

    do {
        const uint8x16_t x  = load_cdef_u8x16(in, width);
        const int8x16_t  c0 = constrain_pair_u8(
            load_cdef_u8x16(in + d0, width), load_cdef_u8x16(in - d0, width), x, strength, neg_shift);
        const int8x16_t c1 = constrain_pair_u8(
            load_cdef_u8x16(in + d1, width), load_cdef_u8x16(in - d1, width), x, strength, neg_shift);

        // C computes (8 + sum - (sum < 0)) >> 4 with sum = 3 * (c0 + c1) or 4 * c0 + 2 * c1. The sum does not fit in 8
        // bits but half = (sum - (sum < 0)) >> 1 does, and (half + 4) >> 3 is the same value.
        int8x16_t half;
        if (taps_3_3) {
            const int8x16_t c    = vaddq_s8(c0, c1);
            const int8x16_t sign = vreinterpretq_s8_u8(vcltzq_s8(c));
            half                 = vhaddq_s8(vaddq_s8(c, c), vaddq_s8(c, sign));
        } else {
            const int8x16_t c = vaddq_s8(vaddq_s8(c0, c0), c1);
            half              = vaddq_s8(c, vreinterpretq_s8_u8(vcltzq_s8(c)));
        }
        // The taps add up to 12 / 16, so the result stays between the samples it was made from: no overflow
        const uint8x16_t res = vaddq_u8(x, vreinterpretq_u8_s8(vrshrq_n_s8(half, 3)));

        const uint16x8_t lo = vmovl_u8(vget_low_u8(res));
        const uint16x8_t hi = vmovl_u8(vget_high_u8(res));
        if (width == 8) {
            vst1q_u16(dst, lo);
            vst1q_u16(dst + dstride, hi);
        } else {
            store_u16x4_strided_x2(dst, dstride, lo);
            store_u16x4_strided_x2(dst + 2 * dstride, dstride, hi);
        }
        in += rows * CDEF_BSTRIDE;
        dst += rows * dstride;
        height -= rows;
    } while (height != 0);
}

void av2_cdef_filter_16_1_neon(uint16_t* const dst16, int dstride, const uint16_t* in, int pri_strength,
                               int sec_strength, int dir, int pri_damping, int sec_damping, int coeff_shift,
                               int block_width, int block_height) {
    if (coeff_shift == 0 && pri_strength && cdef_has_no_border(in, block_width, block_height)) {
        if (block_width == 8) {
            filter_block_primary_u8(dst16, dstride, in, pri_strength, dir, pri_damping, 8, block_height);
        } else {
            filter_block_primary_u8(dst16, dstride, in, pri_strength, dir, pri_damping, 4, block_height);
        }
        return;
    }
    if (block_width == 8) {
        filter_block_8xh(dst16,
                         dstride,
                         in,
                         pri_strength,
                         sec_strength,
                         dir,
                         pri_damping,
                         sec_damping,
                         coeff_shift,
                         block_height,
                         /*enable_primary=*/1,
                         /*enable_secondary=*/0);

    } else {
        filter_block_4xh(dst16,
                         dstride,
                         in,
                         pri_strength,
                         sec_strength,
                         dir,
                         pri_damping,
                         sec_damping,
                         coeff_shift,
                         block_height,
                         /*enable_primary=*/1,
                         /*enable_secondary=*/0);
    }
}

void av2_cdef_filter_16_2_neon(uint16_t* const dst16, int dstride, const uint16_t* in, int pri_strength,
                               int sec_strength, int dir, int pri_damping, int sec_damping, int coeff_shift,
                               int block_width, int block_height) {
    if (block_width == 8) {
        filter_block_8xh(dst16,
                         dstride,
                         in,
                         pri_strength,
                         sec_strength,
                         dir,
                         pri_damping,
                         sec_damping,
                         coeff_shift,
                         block_height,
                         /*enable_primary=*/0,
                         /*enable_secondary=*/1);

    } else {
        filter_block_4xh(dst16,
                         dstride,
                         in,
                         pri_strength,
                         sec_strength,
                         dir,
                         pri_damping,
                         sec_damping,
                         coeff_shift,
                         block_height,
                         /*enable_primary=*/0,
                         /*enable_secondary=*/1);
    }
}

void av2_cdef_filter_16_3_neon(uint16_t* dst16, int dstride, const uint16_t* in, int pri_strength, int sec_strength,
                               int dir, int pri_damping, int sec_damping, int coeff_shift, int block_width,
                               int block_height) {
    (void)pri_strength;
    (void)sec_strength;
    (void)dir;
    (void)pri_damping;
    (void)sec_damping;
    (void)coeff_shift;

    if (block_width == 8) {
        do {
            const uint16x8_t row0 = vld1q_u16(in + 0 * CDEF_BSTRIDE);
            const uint16x8_t row1 = vld1q_u16(in + 1 * CDEF_BSTRIDE);
            const uint16x8_t row2 = vld1q_u16(in + 2 * CDEF_BSTRIDE);
            const uint16x8_t row3 = vld1q_u16(in + 3 * CDEF_BSTRIDE);
            vst1q_u16(dst16 + 0 * dstride, row0);
            vst1q_u16(dst16 + 1 * dstride, row1);
            vst1q_u16(dst16 + 2 * dstride, row2);
            vst1q_u16(dst16 + 3 * dstride, row3);

            in += 4 * CDEF_BSTRIDE;
            dst16 += 4 * dstride;
            block_height -= 4;
        } while (block_height != 0);

    } else {
        do {
            const uint16x4_t row0 = vld1_u16(in + 0 * CDEF_BSTRIDE);
            const uint16x4_t row1 = vld1_u16(in + 1 * CDEF_BSTRIDE);
            const uint16x4_t row2 = vld1_u16(in + 2 * CDEF_BSTRIDE);
            const uint16x4_t row3 = vld1_u16(in + 3 * CDEF_BSTRIDE);
            vst1_u16(dst16 + 0 * dstride, row0);
            vst1_u16(dst16 + 1 * dstride, row1);
            vst1_u16(dst16 + 2 * dstride, row2);
            vst1_u16(dst16 + 3 * dstride, row3);

            in += 4 * CDEF_BSTRIDE;
            dst16 += 4 * dstride;
            block_height -= 4;
        } while (block_height != 0);
    }
}

/* Direction search for two 8x8 blocks. */
void av2_cdef_find_dir_dual_neon(const uint16_t* img1, const uint16_t* img2, int stride, int32_t* var_out_1st,
                                 int32_t* var_out_2nd, int coeff_shift, int* out_dir_1st_8x8, int* out_dir_2nd_8x8) {
    // Process first 8x8.
    *out_dir_1st_8x8 = av2_cdef_find_dir(img1, stride, var_out_1st, coeff_shift);

    // Process second 8x8.
    *out_dir_2nd_8x8 = av2_cdef_find_dir(img2, stride, var_out_2nd, coeff_shift);
}
