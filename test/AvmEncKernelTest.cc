/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */

/******************************************************************************
 * @file AvmEncKernelTest.cc
 *
 * @brief Unit tests of small encoder kernels against the C reference:
 * - fwd_stxfm_neon
 * - av2_get_nz_map_contexts_neon
 *
 ******************************************************************************/

#include <stdint.h>
#include <string.h>

#include "gtest/gtest.h"
#include "aom_dsp_rtcd.h"
#include "common_dsp_rtcd.h"
#include "config/av2_rtcd.h"
#include "av2/common/av2_txfm.h"
#include "av2/common/scan.h"
#include "av2/common/txb_common.h"
#include "random.h"

#if ARCH_AARCH64
using svt_av2_test_tool::SVTRandom;

namespace {

TEST(AvmEncKernelTest, FwdStxfm) {
    av2_init_stxfm_kernels();
    SVTRandom rnd(0, 1 << 30);
    tran_low_t src[64], ref[64], tst[64];
    for (int size = 0; size < 4; ++size) {
        const int sets = size ? IST_8x8_SET_SIZE : IST_4x4_SET_SIZE;
        for (int set = 0; set < sets; ++set) {
            for (uint8_t type = 0; type < STX_TYPES - 1; ++type) {
                for (int i = 0; i < 60; ++i) {
                    // Ranges from a few levels to more than 16 bits, extremes
                    const int bits = 1 + rnd.random() % 17;
                    const bool extreme = i % 4 == 0;
                    for (tran_low_t &s : src) {
                        const int v = rnd.random() & ((1 << bits) - 1);
                        s = extreme ? (1 << AVMMIN(bits, 15)) - 1 : v;
                        if (rnd.random() & 1)
                            s = extreme ? -s - 1 : -s;
                        if (i % 20 == 1)
                            s = 0;
                    }
                    const int bd = i & 1 ? 10 : 8;
                    memset(ref, 0x55, sizeof(ref));
                    memset(tst, 0x55, sizeof(tst));
                    const PREDICTION_MODE mode =
                        static_cast<PREDICTION_MODE>(set);
                    fwd_stxfm_c(src, ref, mode, type, size, bd);
                    fwd_stxfm_neon(src, tst, mode, type, size, bd);
                    for (int k = 0; k < 64; ++k)
                        ASSERT_EQ(ref[k], tst[k])
                            << "coefficient " << k << " size " << size
                            << " set " << set << " type " << (int)type;
                }
            }
        }
    }
}

TEST(AvmEncKernelTest, NzMapContexts) {
    SVTRandom rnd(0, 1 << 30);
    static tran_low_t coeff[1024];
    static uint8_t buf[TX_PAD_2D];
    static int8_t ref[1024 + 16], tst[1024 + 16];
    for (int t = 0; t < TX_SIZES_ALL; ++t) {
        const TX_SIZE tx_size = (TX_SIZE)t;
        const int width = AVMMIN(tx_size_wide[tx_size], 32);
        const int height = AVMMIN(tx_size_high[tx_size], 32);
        const int16_t *scan = get_scan(tx_size, DCT_DCT)->scan;
        for (int i = 0; i < 400; ++i) {
            const int n = width * height;
            const int eob =
                1 + rnd.random() % (i & 1 ? n : AVMMIN(n, 40));
            const int range = 1 << (rnd.random() % 9);
            memset(coeff, 0, sizeof(coeff));
            for (int k = 0; k < eob; ++k)
                coeff[scan[k]] = (int)(rnd.random() % range) *
                                 (rnd.random() & 1 ? -1 : 1);
            memset(buf, 0, sizeof(buf));
            uint8_t *const levels = set_levels(buf, width);
            av2_txb_init_levels_c(coeff, width, height, levels);
            memset(ref, 0, sizeof(ref));
            memset(tst, 0, sizeof(tst));
            memset(tst + n, 0x55, 16);
            av2_get_nz_map_contexts_c(
                levels, scan, eob, tx_size, TX_CLASS_2D, ref, 0);
            av2_get_nz_map_contexts_neon(
                levels, scan, eob, tx_size, TX_CLASS_2D, tst, 0);
            for (int k = 0; k < eob; ++k)
                ASSERT_EQ(ref[scan[k]], tst[scan[k]])
                    << "scan position " << k << " eob " << eob << " tx_size "
                    << t;
            for (int k = 0; k < 16; ++k)
                ASSERT_EQ(tst[n + k], 0x55) << "write past the block";
        }
    }
}

}  // namespace
#endif  // ARCH_AARCH64
