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
#include <string.h>

#include "config/av2_rtcd.h"
#include "av2/common/av2_txfm.h"
#include "av2/common/common_data.h"
#include "av2/common/idct.h"
#include "av2/common/txb_common.h"
#include "dav2d_itx_neon.h"

#define MAX_1D 32

// First pass: transforms the first howmany lines of c and writes them to dst transposed. c is cleared.
typedef void (*InvRowFn)(int16_t* dst, ptrdiff_t dst_stride, int16_t* c, ptrdiff_t stride, int shift, int is_rect2,
                         int howmany);
// Second pass: adds the result to dst. w and h are the block size, up to 64.
typedef void (*InvColFn)(uint8_t* dst, ptrdiff_t dst_stride, const int16_t* c, ptrdiff_t stride, int w, int h,
                         int shift, int howmany);
typedef void (*Inv4x4Fn)(uint8_t* dst, ptrdiff_t dst_stride, int16_t* c, int txtp);

#define INV_KINDS 6

// Indexed by log2(size) - 2 and by the 1-D transform type.
static const InvRowFn row_fns[4][INV_KINDS] = {
    {[DCT2] = svt_dav2d_inv_dct4_1d_row_8bpc_neon,
     [IDT]  = svt_dav2d_inv_identity4_1d_row_8bpc_neon,
     [DST7] = svt_dav2d_inv_adst4_1d_row_8bpc_neon,
     [DCT8] = svt_dav2d_inv_flipadst4_1d_row_8bpc_neon},
    {[DCT2] = svt_dav2d_inv_dct8_1d_row_8bpc_neon,
     [IDT]  = svt_dav2d_inv_identity8_1d_row_8bpc_neon,
     [DST7] = svt_dav2d_inv_adst8_1d_row_8bpc_neon,
     [DCT8] = svt_dav2d_inv_flipadst8_1d_row_8bpc_neon,
     [DDTX] = svt_dav2d_inv_ddt8_1d_row_8bpc_neon,
     [FDDT] = svt_dav2d_inv_flipddt8_1d_row_8bpc_neon},
    {[DCT2] = svt_dav2d_inv_dct16_1d_row_8bpc_neon,
     [IDT]  = svt_dav2d_inv_identity16_1d_row_8bpc_neon,
     [DST7] = svt_dav2d_inv_adst16_1d_row_8bpc_neon,
     [DCT8] = svt_dav2d_inv_flipadst16_1d_row_8bpc_neon,
     [DDTX] = svt_dav2d_inv_ddt16_1d_row_8bpc_neon,
     [FDDT] = svt_dav2d_inv_flipddt16_1d_row_8bpc_neon},
    {[DCT2] = svt_dav2d_inv_dct32_1d_row_8bpc_neon, [IDT] = svt_dav2d_inv_identity32_1d_row_8bpc_neon},
};

static const InvColFn col_fns[4][INV_KINDS] = {
    {[DCT2] = svt_dav2d_inv_dct4_1d_col_8bpc_neon,
     [IDT]  = svt_dav2d_inv_identity4_1d_col_8bpc_neon,
     [DST7] = svt_dav2d_inv_adst4_1d_col_8bpc_neon,
     [DCT8] = svt_dav2d_inv_flipadst4_1d_col_8bpc_neon},
    {[DCT2] = svt_dav2d_inv_dct8_1d_col_8bpc_neon,
     [IDT]  = svt_dav2d_inv_identity8_1d_col_8bpc_neon,
     [DST7] = svt_dav2d_inv_adst8_1d_col_8bpc_neon,
     [DCT8] = svt_dav2d_inv_flipadst8_1d_col_8bpc_neon,
     [DDTX] = svt_dav2d_inv_ddt8_1d_col_8bpc_neon,
     [FDDT] = svt_dav2d_inv_flipddt8_1d_col_8bpc_neon},
    {[DCT2] = svt_dav2d_inv_dct16_1d_col_8bpc_neon,
     [IDT]  = svt_dav2d_inv_identity16_1d_col_8bpc_neon,
     [DST7] = svt_dav2d_inv_adst16_1d_col_8bpc_neon,
     [DCT8] = svt_dav2d_inv_flipadst16_1d_col_8bpc_neon,
     [DDTX] = svt_dav2d_inv_ddt16_1d_col_8bpc_neon,
     [FDDT] = svt_dav2d_inv_flipddt16_1d_col_8bpc_neon},
    {[DCT2] = svt_dav2d_inv_dct32_1d_col_8bpc_neon, [IDT] = svt_dav2d_inv_identity32_1d_col_8bpc_neon},
};

// Indexed by the row type, then the column type.
static const Inv4x4Fn inv_4x4_fns[4][4] = {
    [DCT2] = {[DCT2] = svt_dav2d_inv_txfm_add_4x4_dct_dct_8bpc_neon,
              [IDT]  = svt_dav2d_inv_txfm_add_4x4_dct_identity_8bpc_neon,
              [DST7] = svt_dav2d_inv_txfm_add_4x4_dct_adst_8bpc_neon,
              [DCT8] = svt_dav2d_inv_txfm_add_4x4_dct_flipadst_8bpc_neon},
    [IDT]  = {[DCT2] = svt_dav2d_inv_txfm_add_4x4_identity_dct_8bpc_neon,
              [IDT]  = svt_dav2d_inv_txfm_add_4x4_identity_identity_8bpc_neon,
              [DST7] = svt_dav2d_inv_txfm_add_4x4_identity_adst_8bpc_neon,
              [DCT8] = svt_dav2d_inv_txfm_add_4x4_identity_flipadst_8bpc_neon},
    [DST7] = {[DCT2] = svt_dav2d_inv_txfm_add_4x4_adst_dct_8bpc_neon,
              [IDT]  = svt_dav2d_inv_txfm_add_4x4_adst_identity_8bpc_neon,
              [DST7] = svt_dav2d_inv_txfm_add_4x4_adst_adst_8bpc_neon,
              [DCT8] = svt_dav2d_inv_txfm_add_4x4_adst_flipadst_8bpc_neon},
    [DCT8] = {[DCT2] = svt_dav2d_inv_txfm_add_4x4_flipadst_dct_8bpc_neon,
              [IDT]  = svt_dav2d_inv_txfm_add_4x4_flipadst_identity_8bpc_neon,
              [DST7] = svt_dav2d_inv_txfm_add_4x4_flipadst_adst_8bpc_neon,
              [DCT8] = svt_dav2d_inv_txfm_add_4x4_flipadst_flipadst_8bpc_neon},
};

// Returns the number of rows, rounded up to 4, with nonzero coefficients, or 0 if only the DC can be nonzero
static int load_coeffs(const tran_low_t* input, int16_t* c, int width, int height, int sqrt2, int transpose) {
    int       rows = 4;
    int16x4_t all  = vdup_n_s16(0);
    for (int y = 0; y < height; y += 4) {
        int16x4_t any = vdup_n_s16(0);
        for (int x = 0; x < width; x += 4) {
            int16x4_t v[4];
            for (int i = 0; i < 4; i++) {
                int32x4_t a = vld1q_s32(input + (y + i) * width + x);
                if (sqrt2) {
                    const int32x2_t lo = vrshrn_n_s64(vmull_n_s32(vget_low_s32(a), NewInvSqrt2), NewSqrt2Bits);
                    a                  = vrshrn_high_n_s64(lo, vmull_high_n_s32(a, NewInvSqrt2), NewSqrt2Bits);
                }
                v[i] = vqmovn_s32(a);
            }
            any = vorr_s16(any, vorr_s16(vorr_s16(v[0], v[1]), vorr_s16(v[2], v[3])));
            all = vorr_s16(all, vorr_s16(vorr_s16(v[1], v[2]), v[3]));
            all = vorr_s16(all, (x | y) ? v[0] : vset_lane_s16(0, v[0], 0));
            if (!transpose) {
                for (int i = 0; i < 4; i++) {
                    vst1_s16(c + (y + i) * width + x, v[i]);
                }
                continue;
            }
            const int16x4x2_t t0 = vtrn_s16(v[0], v[1]);
            const int16x4x2_t t1 = vtrn_s16(v[2], v[3]);
            const int32x2x2_t u0 = vtrn_s32(vreinterpret_s32_s16(t0.val[0]), vreinterpret_s32_s16(t1.val[0]));
            const int32x2x2_t u1 = vtrn_s32(vreinterpret_s32_s16(t0.val[1]), vreinterpret_s32_s16(t1.val[1]));
            vst1_s16(c + (x + 0) * height + y, vreinterpret_s16_s32(u0.val[0]));
            vst1_s16(c + (x + 1) * height + y, vreinterpret_s16_s32(u1.val[0]));
            vst1_s16(c + (x + 2) * height + y, vreinterpret_s16_s32(u0.val[1]));
            vst1_s16(c + (x + 3) * height + y, vreinterpret_s16_s32(u1.val[1]));
        }
        if (vget_lane_u64(vreinterpret_u64_s16(any), 0)) {
            rows = y + 4;
        }
    }
    return vget_lane_u64(vreinterpret_u64_s16(all), 0) ? rows : 0;
}

void inv_txfm_lbd_neon(const tran_low_t* input, uint8_t* dest, int stride, const TxfmParam* txfm_param) {
    const TX_SIZE tx_size       = txfm_param->tx_size;
    const int     tx_width      = tx_size_wide[tx_size];
    const int     tx_height     = tx_size_high[tx_size];
    const int     width         = AVMMIN(MAX_1D, tx_width);
    const int     height        = AVMMIN(MAX_1D, tx_height);
    const int     tx_wide_index = AVMMIN(MAX_TX_SIZE_LOG2 - 1, tx_size_wide_log2[tx_size]) - 2;
    const int     tx_high_index = AVMMIN(MAX_TX_SIZE_LOG2 - 1, tx_size_high_log2[tx_size]) - 2;
    const int     sqrt2         = (tx_size_wide_log2[tx_size] + tx_size_high_log2[tx_size]) & 1;

    int tx_type_row = g_hor_tx_type[txfm_param->primary_tx_type];
    int tx_type_col = g_ver_tx_type[txfm_param->primary_tx_type];
    if (txfm_param->use_ddt) {
        const int use_ddt_row = (width == 4 && REPLACE_ADST4) || (width == 8 && REPLACE_ADST8) ||
            (width == 16 && REPLACE_ADST16);
        if (use_ddt_row && (tx_type_row == DST7 || tx_type_row == DCT8)) {
            tx_type_row = (tx_type_row == DST7) ? DDTX : FDDT;
        }
        const int use_ddt_col = (height == 4 && REPLACE_ADST4) || (height == 8 && REPLACE_ADST8) ||
            (height == 16 && REPLACE_ADST16);
        if (use_ddt_col && (tx_type_col == DST7 || tx_type_col == DCT8)) {
            tx_type_col = (tx_type_col == DST7) ? DDTX : FDDT;
        }
    }

    const InvRowFn row_fn = row_fns[tx_wide_index][tx_type_row];
    const InvColFn col_fn = col_fns[tx_high_index][tx_type_col];
    if (txfm_param->lossless || !row_fn || !col_fn) {
        inv_txfm_lbd_c(input, dest, stride, txfm_param);
        return;
    }
    assert(txfm_param->bd == 8);

    DECLARE_ALIGNED(16, int16_t, c[MAX_1D * MAX_1D]);
    const int rows   = load_coeffs(input, c, width, height, sqrt2, tx_type_row != IDT);
    const int shift0 = inv_tx_shift[tx_size][0];
    const int shift1 = inv_tx_shift[tx_size][1];
    // is_rect2 is 0 below: load_coeffs() did the scaling for 2:1 shapes
    if (rows == 0 && tx_type_row == DCT2 && tx_type_col == DCT2) {
        svt_dav2d_itx_dc_only_8bpc_neon(dest, stride, c, shift0, shift1, tx_width, tx_height, 0);
        return;
    }
    if (tx_size == TX_4X4 && tx_type_row < 4 && tx_type_col < 4) {
        inv_4x4_fns[tx_type_row][tx_type_col](dest, stride, c, 0);
        return;
    }
    DECLARE_ALIGNED(16, int16_t, tmp[MAX_1D * MAX_1D]);
    row_fn(tmp, width, c, height, shift0, 0, AVMMAX(rows, 4));
    col_fn(dest, stride, tmp, width, tx_width, tx_height, shift1, width);
}
