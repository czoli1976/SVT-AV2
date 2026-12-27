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
 * @file CompoundAverageTest.cc
 *
 * @brief Unit tests of the averages of two predictions against the C reference:
 * - svt_av2_average_pred_neon
 * - svt_av2_average_conv_neon
 *
 ******************************************************************************/

#include <stdint.h>
#include <string.h>

#include "gtest/gtest.h"
#include "common_dsp_rtcd.h"
#include "config/av2_rtcd.h"
#include "random.h"

#if ARCH_AARCH64
using svt_av2_test_tool::SVTRandom;

namespace {

// All predictions of 4x4 to 256x256 with a guard column
TEST(CompoundAverageTest, AveragePred) {
    SVTRandom rnd(0, 1 << 30);
    static uint8_t a[256 * 272], b[256 * 272];
    static uint16_t a16[256 * 256], b16[256 * 256];
    static uint8_t ref[256 * 272], tst[256 * 272];
    for (int w = 4; w <= 256; w *= 2) {
        for (int h = 4; h <= 256; h *= 2) {
            for (int i = 0; i < 6; ++i) {
                for (size_t k = 0; k < sizeof(a); ++k) {
                    a[k] = i ? rnd.random() : -(rnd.random() & 1);
                    b[k] = i ? rnd.random() : -(rnd.random() & 1);
                }
                memset(ref, 0x33, sizeof(ref));
                memset(tst, 0x33, sizeof(tst));
                svt_av2_average_pred_c(ref, 272, a, 264, b, 256, w, h);
                svt_av2_average_pred_neon(tst, 272, a, 264, b, 256, w, h);
                ASSERT_EQ(0, memcmp(ref, tst, sizeof(ref)))
                    << w << "x" << h << " pixels";

                // Output of the compound convolutions: 8-bit samples times 16
                // plus the offset, with the overshoot of the filters
                for (int k = 0; k < w * h; ++k) {
                    a16[k] = 6144 - 2000 + rnd.random() % (4080 + 4000);
                    b16[k] = 6144 - 2000 + rnd.random() % (4080 + 4000);
                }
                svt_av2_average_conv_c(ref, 272, a16, b16, w, h);
                svt_av2_average_conv_neon(tst, 272, a16, b16, w, h);
                ASSERT_EQ(0, memcmp(ref, tst, sizeof(ref)))
                    << w << "x" << h << " convolution output";
            }
        }
    }
}

}  // namespace
#endif  // ARCH_AARCH64
