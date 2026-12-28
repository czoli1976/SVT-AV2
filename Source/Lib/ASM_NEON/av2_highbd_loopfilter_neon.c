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
#include <stdbool.h>

#include "common_dsp_rtcd.h"
#include "avm_compat/avm_dsp/loopfilter.h"

// Change of the sample next to the edge, times the width of the filter: the ones further away get less in equal steps.
// The four lines across the edge are the four lanes. p1 p0 | q0 q1
static inline int32x4_t edge_delta(uint16x4_t p1, uint16x4_t p0, uint16x4_t q0, uint16x4_t q1, int q_thresh) {
    const int32x4_t limit = vdupq_n_s32(q_thresh);
    const int32x4_t inner = vreinterpretq_s32_u32(vsubl_u16(q0, p0));
    const int32x4_t outer = vreinterpretq_s32_u32(vsubl_u16(q1, p1));
    const int32x4_t delta = vshlq_n_s32(vsubq_s32(vmulq_n_s32(inner, 3), outer), 2);
    return vmaxq_s32(vminq_s32(delta, limit), vnegq_s32(limit));
}

// The change is rounded before its sign is applied, so the two sides round a tie differently
static inline uint16x4_t change_clip(uint16x4_t s, int32x4_t delta, uint16x4_t max, bool pos_side) {
    const int32x4_t wide   = vreinterpretq_s32_u32(vmovl_u16(s));
    const int32x4_t change = vrshrq_n_s32(delta, 3 + DF_SHIFT);
    return vmin_u16(vqmovun_s32(pos_side ? vsubq_s32(wide, change) : vaddq_s32(wide, change)), max);
}

// One side of a horizontal edge, from the row next to the edge outwards
static inline void filter_side(uint16_t* s, ptrdiff_t step, int width, int32x4_t delta, uint16x4_t max, bool pos_side) {
    int32x4_t sum = vmulq_n_s32(delta, width);
    for (int i = 0; i < width; i++) {
        vst1_u16(s, change_clip(vld1_u16(s), sum, max, pos_side));
        sum = vsubq_s32(sum, delta);
        s += step;
    }
}

void avm_highbd_lpf_horizontal_generic_neon(uint16_t* s, int pitch, int filt_width_neg, int filt_width_pos,
                                            const uint16_t* q_thresh, const uint16_t* side_thresh, int bd,
                                            int is_lossless_neg, int is_lossless_pos) {
    const int width = filt_choice_highbd(s, pitch, filt_width_neg, filt_width_pos, *q_thresh, *side_thresh, s + 3);
    const int neg   = AVMMIN(width, (filt_width_neg >> 1) - 1);
    if (neg < 1) {
        return;
    }
    const uint16x4_t max   = vdup_n_u16((1 << bd) - 1);
    const int32x4_t  delta = edge_delta(vld1_u16(s - 2 * pitch),
                                       vld1_u16(s - pitch),
                                       vld1_u16(s),
                                       vld1_u16(s + pitch),
                                       *q_thresh * q_thresh_mults[width - 1]);
    if (!is_lossless_neg) {
        filter_side(s - pitch, -(ptrdiff_t)pitch, neg, vmulq_n_s32(delta, w_mult[neg - 1]), max, false);
    }
    if (!is_lossless_pos) {
        filter_side(s, pitch, width, vmulq_n_s32(delta, w_mult[width - 1]), max, true);
    }
}

// Change the first four or eight samples of one side of a line. steps: what is left of the change at each of them.
static inline void filter_line(uint16_t* s, int32x4_t delta, const int32x4_t* steps, int vectors, uint16x4_t max,
                               bool pos_side) {
    for (int i = 0; i < vectors; i++) {
        vst1_u16(s + 4 * i, change_clip(vld1_u16(s + 4 * i), vmulq_s32(delta, steps[i]), max, pos_side));
    }
}

void avm_highbd_lpf_vertical_generic_neon(uint16_t* s, int pitch, int filt_width_neg, int filt_width_pos,
                                          const uint16_t* q_thresh, const uint16_t* side_thresh, int bd,
                                          int is_lossless_neg, int is_lossless_pos) {
    // ramp + 8 - width: the width steps next to the edge, then zeros
    static const int32_t ramp[16] = {8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0};
    static const int32_t back[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8};

    const int width = filt_choice_highbd(
        s, 1, filt_width_neg, filt_width_pos, *q_thresh, *side_thresh, s + 3 * pitch);
    const int neg = AVMMIN(width, (filt_width_neg >> 1) - 1);
    if (neg < 1) {
        return;
    }
    // p1 p0 q0 q1 of the four lines
    uint16x4_t a = vld1_u16(s - 2), b = vld1_u16(s - 2 + pitch), c = vld1_u16(s - 2 + 2 * pitch),
               d = vld1_u16(s - 2 + 3 * pitch);
    const uint16x4x2_t ab    = vtrn_u16(a, b);
    const uint16x4x2_t cd    = vtrn_u16(c, d);
    const uint32x2x2_t even  = vtrn_u32(vreinterpret_u32_u16(ab.val[0]), vreinterpret_u32_u16(cd.val[0]));
    const uint32x2x2_t odd   = vtrn_u32(vreinterpret_u32_u16(ab.val[1]), vreinterpret_u32_u16(cd.val[1]));
    const int32x4_t    delta = edge_delta(vreinterpret_u16_u32(even.val[0]),
                                       vreinterpret_u16_u32(odd.val[0]),
                                       vreinterpret_u16_u32(even.val[1]),
                                       vreinterpret_u16_u32(odd.val[1]),
                                       *q_thresh * q_thresh_mults[width - 1]);
    const uint16x4_t   max   = vdup_n_u16((1 << bd) - 1);
    int32_t            line[4];
    vst1q_s32(line, delta);

    const int       vec_neg      = neg > 4 ? 2 : 1;
    const int       vec_pos      = width > 4 ? 2 : 1;
    const int32_t*  back_neg     = back + neg + 8 - 4 * vec_neg;
    const int32_t*  ramp_pos     = ramp + 8 - width;
    const int32x4_t steps_neg[2] = {vmulq_n_s32(vld1q_s32(back_neg), w_mult[neg - 1]),
                                    vmulq_n_s32(vld1q_s32(back_neg + 4 * (vec_neg - 1)), w_mult[neg - 1])};
    const int32x4_t steps_pos[2] = {vmulq_n_s32(vld1q_s32(ramp_pos), w_mult[width - 1]),
                                    vmulq_n_s32(vld1q_s32(ramp_pos + 4), w_mult[width - 1])};
    for (int i = 0; i < 4; i++) {
        const int32x4_t dup = vdupq_n_s32(line[i]);
        if (!is_lossless_neg) {
            filter_line(s - 4 * vec_neg, dup, steps_neg, vec_neg, max, false);
        }
        if (!is_lossless_pos) {
            filter_line(s, dup, steps_pos, vec_pos, max, true);
        }
        s += pitch;
    }
}
