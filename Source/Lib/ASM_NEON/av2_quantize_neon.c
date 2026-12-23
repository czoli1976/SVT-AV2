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

#include "aom_dsp_rtcd.h"
#include "config/av2_rtcd.h"
#include "avm_dsp/avm_dsp_common.h"

typedef struct QuantParams {
    int32x4_t thresh, round, quant, quant_shift, dequant, neg_log_scale;
} QuantParams;

// {dc, ac, ac, ac}
static inline int32x4_t dc_ac_s32(const int32_t v[2]) {
    return vsetq_lane_s32(v[0], vdupq_n_s32(v[1]), 0);
}

// Same, with ROUND_POWER_OF_TWO(v, log_scale)
static inline int32x4_t dc_ac_round_s32(const int32_t v[2], int log_scale) {
    return vrshlq_s32(dc_ac_s32(v), vdupq_n_s32(-log_scale));
}

static inline int32x4_t apply_sign_s32(int32x4_t abs, int32x4_t sign) {
    return vsubq_s32(veorq_s32(abs, sign), sign);
}

// Returns the mask of the nonzero quantized values
static AOM_FORCE_INLINE uint32x4_t quantize_4(const QuantParams* p, int is_b, int32x4_t coeff, int32x4_t abs,
                                              uint32x4_t mask, tran_low_t* qcoeff_ptr, tran_low_t* dqcoeff_ptr) {
    const int32x4_t sign = vshrq_n_s32(coeff, 31);
    int32x4_t       q    = vaddq_s32(abs, p->round);
    if (is_b) {
        q = vshlq_n_s32(q, AVM_QM_BITS);
        q = vqdmulhq_s32(vaddq_s32(vqdmulhq_s32(q, p->quant), q), p->quant_shift);
    } else {
        q = vqdmulhq_s32(q, p->quant);
    }
    q                  = vandq_s32(q, vreinterpretq_s32_u32(mask));
    const int32x4_t dq = vshlq_s32(vrshrq_n_s32(vmulq_s32(q, p->dequant), QUANT_TABLE_BITS), p->neg_log_scale);
    vst1q_s32(qcoeff_ptr, apply_sign_s32(q, sign));
    vst1q_s32(dqcoeff_ptr, apply_sign_s32(dq, sign));
    return vtstq_s32(q, q);
}

// Quantizes 4 coefficients with p0 and 4 with p1. Returns the largest iscan of the nonzero ones, or last_iscan.
static AOM_FORCE_INLINE int16x8_t quantize_8(const QuantParams* p0, const QuantParams* p1, int is_b,
                                             const tran_low_t* coeff_ptr, tran_low_t* qcoeff_ptr,
                                             tran_low_t* dqcoeff_ptr, const int16_t* iscan, int16x8_t last_iscan) {
    const int32x4_t  c0 = vld1q_s32(coeff_ptr);
    const int32x4_t  c1 = vld1q_s32(coeff_ptr + 4);
    const int32x4_t  a0 = vabsq_s32(c0);
    const int32x4_t  a1 = vabsq_s32(c1);
    const uint32x4_t m0 = vcgeq_s32(a0, p0->thresh);
    const uint32x4_t m1 = vcgeq_s32(a1, p1->thresh);
    if (!vmaxvq_u32(vorrq_u32(m0, m1))) {
        const int32x4_t zero = vdupq_n_s32(0);
        vst1q_s32(qcoeff_ptr, zero);
        vst1q_s32(qcoeff_ptr + 4, zero);
        vst1q_s32(dqcoeff_ptr, zero);
        vst1q_s32(dqcoeff_ptr + 4, zero);
        return last_iscan;
    }
    const uint32x4_t nz0 = quantize_4(p0, is_b, c0, a0, m0, qcoeff_ptr, dqcoeff_ptr);
    const uint32x4_t nz1 = quantize_4(p1, is_b, c1, a1, m1, qcoeff_ptr + 4, dqcoeff_ptr + 4);
    const uint16x8_t nz  = vuzp1q_u16(vreinterpretq_u16_u32(nz0), vreinterpretq_u16_u32(nz1));
    return vmaxq_s16(last_iscan, vornq_s16(vld1q_s16(iscan), vreinterpretq_s16_u16(nz)));
}

static AOM_FORCE_INLINE uint16_t quantize_neon(const QuantParams* p, int is_b, const tran_low_t* coeff_ptr,
                                               intptr_t n_coeffs, tran_low_t* qcoeff_ptr, tran_low_t* dqcoeff_ptr,
                                               const int16_t* iscan) {
    assert(n_coeffs >= 8 && (n_coeffs & 7) == 0);
    const QuantParams ac = {vdupq_laneq_s32(p->thresh, 1),
                            vdupq_laneq_s32(p->round, 1),
                            vdupq_laneq_s32(p->quant, 1),
                            vdupq_laneq_s32(p->quant_shift, 1),
                            vdupq_laneq_s32(p->dequant, 1),
                            p->neg_log_scale};

    int16x8_t last_iscan = quantize_8(p, &ac, is_b, coeff_ptr, qcoeff_ptr, dqcoeff_ptr, iscan, vdupq_n_s16(-1));
    for (intptr_t i = 8; i < n_coeffs; i += 8) {
        last_iscan = quantize_8(&ac, &ac, is_b, coeff_ptr + i, qcoeff_ptr + i, dqcoeff_ptr + i, iscan + i, last_iscan);
    }
    return (uint16_t)(vmaxvq_s16(last_iscan) + 1);
}

void av2_highbd_quantize_fp_neon(const tran_low_t* coeff_ptr, intptr_t n_coeffs, const int32_t* zbin_ptr,
                                 const int32_t* round_ptr, const int32_t* quant_ptr, const int32_t* quant_shift_ptr,
                                 tran_low_t* qcoeff_ptr, tran_low_t* dqcoeff_ptr, const int32_t* dequant_ptr,
                                 uint16_t* eob_ptr, const int16_t* scan, const int16_t* iscan, int16_t log_scale,
                                 int use_tcq_deadzone_boost) {
    (void)zbin_ptr;
    (void)quant_shift_ptr;
    (void)scan;

    // Smallest abs_coeff that passes the deadzone test of the C code
    const int64_t coeff_scale   = (int64_t)(use_tcq_deadzone_boost == 1 ? 9 : 1) << (1 + log_scale + QUANT_TABLE_BITS);
    const int64_t dequant_scale = use_tcq_deadzone_boost == 1 ? 10 : 1;
    int32_t       thresh[2];
    for (int i = 0; i < 2; i++) {
        thresh[i] = (int32_t)((dequant_scale * dequant_ptr[i] + coeff_scale - 1) / coeff_scale);
    }

    // vqdmulhq_s32() shifts right by 31, the C code by 16 - log_scale + QUANT_FP_BITS. quant is at most 2^23 / 40.
    QuantParams p;
    p.thresh        = dc_ac_s32(thresh);
    p.round         = dc_ac_round_s32(round_ptr, log_scale);
    p.quant         = vshlq_s32(dc_ac_s32(quant_ptr), vdupq_n_s32(15 + log_scale - QUANT_FP_BITS));
    p.quant_shift   = vdupq_n_s32(0);
    p.dequant       = dc_ac_s32(dequant_ptr);
    p.neg_log_scale = vdupq_n_s32(-log_scale);
    *eob_ptr        = quantize_neon(&p, 0, coeff_ptr, n_coeffs, qcoeff_ptr, dqcoeff_ptr, iscan);
}

void avm_highbd_quantize_b_neon(int use_tcq_deadzone_boost, const tran_low_t* coeff_ptr, intptr_t n_coeffs,
                                const int32_t* zbin_ptr, const int32_t* round_ptr, const int32_t* quant_ptr,
                                const int32_t* quant_shift_ptr, tran_low_t* qcoeff_ptr, tran_low_t* dqcoeff_ptr,
                                const int32_t* dequant_ptr, uint16_t* eob_ptr, const int16_t* scan,
                                const int16_t* iscan, const int log_scale) {
    (void)use_tcq_deadzone_boost;
    (void)scan;

    // vqdmulhq_s32() shifts right by 31, the C code by 16 and by 16 - log_scale + AVM_QM_BITS
    QuantParams p;
    p.thresh        = dc_ac_round_s32(zbin_ptr, log_scale);
    p.round         = dc_ac_round_s32(round_ptr, log_scale);
    p.quant         = vshlq_n_s32(dc_ac_s32(quant_ptr), 15);
    p.quant_shift   = vshlq_s32(dc_ac_s32(quant_shift_ptr), vdupq_n_s32(15 + log_scale - AVM_QM_BITS));
    p.dequant       = dc_ac_s32(dequant_ptr);
    p.neg_log_scale = vdupq_n_s32(-log_scale);
    *eob_ptr        = quantize_neon(&p, 1, coeff_ptr, n_coeffs, qcoeff_ptr, dqcoeff_ptr, iscan);
}
