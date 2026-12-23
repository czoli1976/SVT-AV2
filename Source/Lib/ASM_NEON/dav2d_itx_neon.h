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

#ifndef DAV2D_ITX_NEON_H
#define DAV2D_ITX_NEON_H

#include <stddef.h>
#include <stdint.h>

// Kernels of dav2d_itx.S

#define DECLARE_INV_1D(name)                                                                                     \
    void svt_dav2d_inv_##name##_1d_row_8bpc_neon(                                                                \
        int16_t* dst, ptrdiff_t dst_stride, int16_t* c, ptrdiff_t stride, int shift, int is_rect2, int howmany); \
    void svt_dav2d_inv_##name##_1d_col_8bpc_neon(                                                                \
        uint8_t* dst, ptrdiff_t dst_stride, const int16_t* c, ptrdiff_t stride, int w, int h, int shift, int howmany)
DECLARE_INV_1D(dct4);
DECLARE_INV_1D(dct8);
DECLARE_INV_1D(dct16);
DECLARE_INV_1D(dct32);
DECLARE_INV_1D(adst4);
DECLARE_INV_1D(adst8);
DECLARE_INV_1D(adst16);
DECLARE_INV_1D(flipadst4);
DECLARE_INV_1D(flipadst8);
DECLARE_INV_1D(flipadst16);
DECLARE_INV_1D(ddt8);
DECLARE_INV_1D(ddt16);
DECLARE_INV_1D(flipddt8);
DECLARE_INV_1D(flipddt16);
DECLARE_INV_1D(identity4);
DECLARE_INV_1D(identity8);
DECLARE_INV_1D(identity16);
DECLARE_INV_1D(identity32);

#define DECLARE_INV_4X4(name) \
    void svt_dav2d_inv_txfm_add_4x4_##name##_8bpc_neon(uint8_t* dst, ptrdiff_t dst_stride, int16_t* c, int txtp)
DECLARE_INV_4X4(dct_dct);
DECLARE_INV_4X4(dct_identity);
DECLARE_INV_4X4(dct_adst);
DECLARE_INV_4X4(dct_flipadst);
DECLARE_INV_4X4(identity_dct);
DECLARE_INV_4X4(identity_identity);
DECLARE_INV_4X4(identity_adst);
DECLARE_INV_4X4(identity_flipadst);
DECLARE_INV_4X4(adst_dct);
DECLARE_INV_4X4(adst_identity);
DECLARE_INV_4X4(adst_adst);
DECLARE_INV_4X4(adst_flipadst);
DECLARE_INV_4X4(flipadst_dct);
DECLARE_INV_4X4(flipadst_identity);
DECLARE_INV_4X4(flipadst_adst);
DECLARE_INV_4X4(flipadst_flipadst);

void svt_dav2d_itx_dc_only_8bpc_neon(uint8_t* dst, ptrdiff_t dst_stride, int16_t* c, int shift0, int shift1, int w,
                                     int h, int is_rect2);

#endif // DAV2D_ITX_NEON_H
