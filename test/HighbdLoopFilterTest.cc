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

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <tuple>

#include "gtest/gtest.h"

#include "acm_random.h"
#include "common_dsp_rtcd.h"

using libaom_test::ACMRandom;

namespace {

using LpfFunc = decltype(&avm_highbd_lpf_vertical_generic_c);
// reference, tested, vertical edge, bit depth
using LpfParam = std::tuple<LpfFunc, LpfFunc, bool, int>;

constexpr int kStride = 32;
constexpr int kRows = 32;
constexpr int kEdge = 16;

class HighbdLoopFilterTest : public ::testing::TestWithParam<LpfParam> {};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(HighbdLoopFilterTest);

TEST_P(HighbdLoopFilterTest, MatchesC) {
    const LpfFunc ref = std::get<0>(GetParam());
    const LpfFunc tst = std::get<1>(GetParam());
    const bool vertical_edge = std::get<2>(GetParam());
    const int bd = std::get<3>(GetParam());
    // The widths that the filter decision of the encoder makes
    static const int kWidths[][2] = {{4, 4},
                                     {8, 8},
                                     {6, 8},
                                     {14, 14},
                                     {10, 10},
                                     {6, 10},
                                     {14, 18},
                                     {18, 18}};
    const int max = (1 << bd) - 1;
    ACMRandom rnd(ACMRandom::DeterministicSeed());
    uint16_t a[kStride * kRows], b[kStride * kRows];
    const int step = vertical_edge ? 1 : kStride;
    const int along = vertical_edge ? kStride : 1;
    int changed[9] = {0};

    for (int iter = 0; iter < 200000; iter++) {
        const auto &w = kWidths[iter % 8];
        const int lossless = (iter / 8) % 4;
        const uint16_t q = rnd(1 + (rnd(2) ? 64 << (bd - 8) : 4 << (bd - 8)));
        const uint16_t side = rnd(1 + (64 << (bd - 8)));
        // A slope with a jump at the edge and some noise, near the limits of
        // the range at times: the smoother it is, the wider the filter
        const int noise = 1 << rnd(rnd(8) ? 3 : bd);
        const int slope = static_cast<int>(rnd(9)) - 4;
        const int jump = static_cast<int>(rnd(65 << (bd - 8))) - (32 << (bd - 8));
        const int kind = rnd(4);
        const int base = kind == 0 ? 0 : kind == 1 ? max : rnd(max + 1);
        for (int y = 0; y < kRows; y++) {
            for (int x = 0; x < kStride; x++) {
                const int d = (vertical_edge ? x : y) - kEdge;
                const int v = base + slope * d + (d >= 0 ? jump : 0) +
                              static_cast<int>(rnd(noise));
                a[y * kStride + x] = std::min(std::max(v, 0), max);
            }
        }
        uint16_t src[kStride * kRows];
        memcpy(src, a, sizeof(a));
        memcpy(b, a, sizeof(a));
        const int pos = kEdge * step + 8 * along;
        ref(a + pos, kStride, w[0], w[1], &q, &side, bd, lossless & 1,
            lossless >> 1);
        tst(b + pos, kStride, w[0], w[1], &q, &side, bd, lossless & 1,
            lossless >> 1);
        ASSERT_EQ(0, memcmp(a, b, sizeof(a)))
            << "widths " << w[0] << " " << w[1] << " q " << q << " side "
            << side << " lossless " << lossless << " iteration " << iter;
        // Furthest sample that the filter changed after the edge
        int far = 0;
        for (int i = 0; i < 8; i++) {
            for (int l = 0; l < 4; l++) {
                if (a[pos + i * step + l * along] !=
                    src[pos + i * step + l * along]) {
                    far = i + 1;
                }
            }
        }
        changed[far]++;
    }
    // The inputs have to reach the short and the long filters
    for (int i : {0, 1, 2, 3, 4, 6, 8}) {
        EXPECT_GT(changed[i], 100) << "samples changed: " << i;
    }
}

#if defined(ARCH_AARCH64)
INSTANTIATE_TEST_SUITE_P(
    NEON, HighbdLoopFilterTest,
    ::testing::Values(
        LpfParam(avm_highbd_lpf_vertical_generic_c,
                 avm_highbd_lpf_vertical_generic_neon, true, 8),
        LpfParam(avm_highbd_lpf_vertical_generic_c,
                 avm_highbd_lpf_vertical_generic_neon, true, 10),
        LpfParam(avm_highbd_lpf_vertical_generic_c,
                 avm_highbd_lpf_vertical_generic_neon, true, 12),
        LpfParam(avm_highbd_lpf_horizontal_generic_c,
                 avm_highbd_lpf_horizontal_generic_neon, false, 8),
        LpfParam(avm_highbd_lpf_horizontal_generic_c,
                 avm_highbd_lpf_horizontal_generic_neon, false, 10),
        LpfParam(avm_highbd_lpf_horizontal_generic_c,
                 avm_highbd_lpf_horizontal_generic_neon, false, 12)));
#endif

}  // namespace
