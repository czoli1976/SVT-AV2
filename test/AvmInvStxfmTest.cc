/*
 * Copyright(c) 2026 Alliance for Open Media
 *
 * This source code is subject to the terms of the BSD 2 Clause License and the
 * Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License was
 * not distributed with this source code in the LICENSE file, you can obtain it
 * at https://www.aomedia.org/license/software-license. If the Alliance for
 * Open Media Patent License 1.0 was not distributed with this source code in
 * the PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */

/******************************************************************************
 * @file AvmInvStxfmTest.cc
 *
 * @brief Unit test for the inverse secondary transform:
 * - inv_stxfm_{sse4_1, avx2, neon}
 *
 ******************************************************************************/

#include <stdint.h>
#include <string.h>
#include <tuple>

#include "gtest/gtest.h"
#include "aom_dsp_rtcd.h"
#include "common_dsp_rtcd.h"
#include "config/av2_rtcd.h"
#include "av2/common/av2_txfm.h"
#include "random.h"
#include "util.h"

using svt_av2_test_tool::SVTRandom;

namespace {

using InvStxfmFunc = decltype(&inv_stxfm_c);
using InvStxfmParam = std::tuple<uint64_t, InvStxfmFunc>;

class InvStxfmTest : public ::testing::TestWithParam<InvStxfmParam> {
  protected:
    void SetUp() override {
        const uint64_t required = TEST_GET_PARAM(0);
        if ((svt_aom_get_cpu_flags_to_use() & required) != required)
            GTEST_SKIP() << "instruction set not supported by the CPU";
        av2_init_stxfm_kernels();
    }

    // Every kernel for each size class: 0 is 4x4, 1 the reduced 8x8, 2 the
    // full 8x8 and 3 the ADST 8x8
    void run(bool extreme) {
        const InvStxfmFunc test = TEST_GET_PARAM(1);
        SVTRandom rnd(16, true);
        for (const int bd : {8, 10}) {
            const int max = (1 << (bd + 7)) - 1;
            for (int size = 0; size < 4; ++size) {
                const int sets = size ? IST_8x8_SET_SIZE : IST_4x4_SET_SIZE;
                for (int set = 0; set < sets; ++set) {
                    for (uint8_t type = 0; type < STX_TYPES - 1; ++type) {
                        for (int i = 0; i < 20; ++i) {
                            compare(
                                test, rnd, set, type, size, bd, max, extreme);
                            if (HasFatalFailure())
                                return;
                        }
                    }
                }
            }
        }
    }

  private:
    void compare(InvStxfmFunc test, SVTRandom &rnd, int set, uint8_t type,
                 int size, int bd, int max, bool extreme) {
        DECLARE_ALIGNED(32, tran_low_t, src[64]);
        DECLARE_ALIGNED(32, tran_low_t, dst_ref[64]);
        DECLARE_ALIGNED(32, tran_low_t, dst_tst[64]);
        for (tran_low_t &s : src) {
            const int r = rnd.random();
            s = extreme ? (r & 1 ? max : -max - 1) : r % (max + 1);
        }
        memset(dst_ref, 0, sizeof(dst_ref));
        memset(dst_tst, 0, sizeof(dst_tst));
        const PREDICTION_MODE mode = static_cast<PREDICTION_MODE>(set);
        inv_stxfm_c(src, dst_ref, mode, type, size, bd);
        test(src, dst_tst, mode, type, size, bd);
        const int count = size ? IST_8x8_WIDTH : IST_4x4_WIDTH;
        for (int i = 0; i < count; ++i)
            ASSERT_EQ(dst_ref[i], dst_tst[i])
                << "coefficient " << i << " size " << size << " set " << set
                << " type " << (int)type << " bd " << bd;
    }
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(InvStxfmTest);

TEST_P(InvStxfmTest, RandomTest) {
    run(false);
}

TEST_P(InvStxfmTest, ExtremeTest) {
    run(true);
}

#ifdef ARCH_X86_64
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, InvStxfmTest,
    ::testing::Values(std::make_tuple((uint64_t)SVT_CPU_FLAGS_SSE4_1,
                                      inv_stxfm_sse4_1)));
INSTANTIATE_TEST_SUITE_P(AVX2, InvStxfmTest,
                         ::testing::Values(std::make_tuple(
                             (uint64_t)SVT_CPU_FLAGS_AVX2, inv_stxfm_avx2)));
#endif  // ARCH_X86_64

#ifdef ARCH_AARCH64
INSTANTIATE_TEST_SUITE_P(NEON, InvStxfmTest,
                         ::testing::Values(std::make_tuple(
                             (uint64_t)SVT_CPU_FLAGS_NEON, inv_stxfm_neon)));
#endif  // ARCH_AARCH64

}  // namespace
