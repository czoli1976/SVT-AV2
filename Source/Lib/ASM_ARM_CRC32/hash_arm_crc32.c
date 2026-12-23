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

#include <assert.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <arm_acle.h>
#endif
#include <string.h>

#include "config/av2_rtcd.h"

uint64_t av2_tx_cache_hash_arm_crc32(const int16_t* residual, int stride, int tx_w, int tx_h, int qindex,
                                     int txb_skip_ctx, int dc_sign_ctx) {
    assert(stride >= tx_w);
    assert((tx_w & 3) == 0);
    uint32_t crc_lo = 0xFFFFFFFFu;
    uint32_t crc_hi = 0x9E3779B9u;
    for (int r = 0; r < tx_h; ++r) {
        const int16_t* row = residual + (size_t)r * stride;
        for (int c = 0; c < tx_w; c += 4) {
            uint64_t v;
            memcpy(&v, &row[c], sizeof(v));
            crc_lo = __crc32cd(crc_lo, v);
            crc_hi = __crc32cd(crc_hi, v ^ 0xA5A5A5A5A5A5A5A5ULL);
        }
    }
    const uint64_t meta0 = ((uint64_t)qindex << 32) | ((uint64_t)txb_skip_ctx << 16) | (uint32_t)dc_sign_ctx;
    const uint64_t meta1 = ((uint64_t)tx_w << 32) | (uint32_t)tx_h;
    crc_lo               = __crc32cd(crc_lo, meta0);
    crc_hi               = __crc32cd(crc_hi, meta1);
    return ((uint64_t)crc_hi << 32) | crc_lo;
}
