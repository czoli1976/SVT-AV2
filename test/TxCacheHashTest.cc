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

#include <stdint.h>
#include <tuple>

#include "gtest/gtest.h"
#include "common_dsp_rtcd.h"
#include "config/av2_rtcd.h"
#include "random.h"
#include "util.h"

using svt_av2_test_tool::SVTRandom;

namespace {

using TxCacheHashFunc = decltype(&av2_tx_cache_hash_c);
using TxCacheHashParam = std::tuple<uint64_t, TxCacheHashFunc>;

class TxCacheHashTest : public ::testing::TestWithParam<TxCacheHashParam> {};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(TxCacheHashTest);

TEST_P(TxCacheHashTest, MatchTest) {
    const uint64_t required = TEST_GET_PARAM(0);
    if ((svt_aom_get_cpu_flags_to_use() & required) != required)
        GTEST_SKIP() << "instruction set not supported by the CPU";
    const TxCacheHashFunc hash = TEST_GET_PARAM(1);

    SVTRandom rnd(16, true);
    static int16_t residual[64 * 80];
    for (int w = 4; w <= 64; w *= 2) {
        for (int h = 4; h <= 64; h *= 2) {
            for (int stride = w; stride <= w + 16; stride += 4) {
                for (int16_t &r : residual)
                    r = (int16_t)rnd.random();
                const int qindex = rnd.Rand8();
                const int ctx = rnd.Rand8() % 41;
                const int dc_ctx = rnd.Rand8() % 5 - 2;
                ASSERT_EQ(av2_tx_cache_hash_c(
                              residual, stride, w, h, qindex, ctx, dc_ctx),
                          hash(residual, stride, w, h, qindex, ctx, dc_ctx))
                    << w << "x" << h << " stride " << stride;
            }
        }
    }
}

#if HAVE_ARM_CRC32
INSTANTIATE_TEST_SUITE_P(
    ARM_CRC32, TxCacheHashTest,
    ::testing::Values(std::make_tuple((uint64_t)SVT_CPU_FLAGS_ARM_CRC32,
                                      av2_tx_cache_hash_arm_crc32)));
#endif  // HAVE_ARM_CRC32

}  // namespace
