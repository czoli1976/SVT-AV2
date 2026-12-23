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
 * @file AvmLbdIbpTest.cc
 *
 * @brief Unit test for the 8-bit intra bi-prediction blend:
 * - ibp_dr_prediction_z{1, 3}_lbd_neon
 *
 ******************************************************************************/

#include <stdint.h>
#include <string.h>
#include <tuple>

#include "gtest/gtest.h"
#include "common_dsp_rtcd.h"
#include "random.h"
#include "util.h"

using svt_av2_test_tool::SVTRandom;

namespace {

using IbpFunc = decltype(&ibp_dr_prediction_z1_lbd_c);
using IbpParam = std::tuple<IbpFunc, IbpFunc>;

class AvmLbdIbpTest : public ::testing::TestWithParam<IbpParam> {
  protected:
    static constexpr int kStride = 80;
    static constexpr int kSecondStride = 72;

    // The samples right of and below the block must stay as they are
    void run(bool extreme) {
        SVTRandom rnd(8, false);
        const auto sample = [&]() -> uint8_t {
            const int r = rnd.random();
            return extreme ? (r & 1 ? 255 : 0) : r;
        };
        for (int w = 4; w <= 64; w *= 2) {
            for (int h = 4; h <= 64; h *= 2) {
                for (int mode = 0; mode < DIR_MODES_0_90; ++mode) {
                    for (auto &rows : weights_)
                        for (auto &row : rows)
                            for (IbpWeightsType &weight : row)
                                weight =
                                    extreme
                                        ? (rnd.random() & 1) * IBP_WEIGHT_MAX
                                        : rnd.random() % (IBP_WEIGHT_MAX + 1);
                    for (uint8_t &s : second_)
                        s = sample();
                    for (int i = 0; i < kStride * 65; ++i)
                        ref_[i] = tst_[i] = sample();
                    TEST_GET_PARAM(0)
                    (weights_,
                     mode,
                     ref_,
                     kStride,
                     second_,
                     kSecondStride,
                     w,
                     h);
                    TEST_GET_PARAM(1)
                    (weights_,
                     mode,
                     tst_,
                     kStride,
                     second_,
                     kSecondStride,
                     w,
                     h);
                    ASSERT_EQ(0, memcmp(ref_, tst_, sizeof(ref_)))
                        << w << "x" << h << " mode " << mode;
                }
            }
        }
    }

  private:
    IbpWeightsType weights_[DIR_MODES_0_90][IBP_WEIGHT_SIZE][IBP_WEIGHT_SIZE];
    uint8_t second_[kSecondStride * 64];
    uint8_t ref_[kStride * 65];
    uint8_t tst_[kStride * 65];
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AvmLbdIbpTest);

TEST_P(AvmLbdIbpTest, RandomTest) {
    run(false);
}

TEST_P(AvmLbdIbpTest, ExtremeTest) {
    run(true);
}

#ifdef ARCH_AARCH64
INSTANTIATE_TEST_SUITE_P(
    NEON, AvmLbdIbpTest,
    ::testing::Values(std::make_tuple(ibp_dr_prediction_z1_lbd_c,
                                      ibp_dr_prediction_z1_lbd_neon),
                      std::make_tuple(ibp_dr_prediction_z3_lbd_c,
                                      ibp_dr_prediction_z3_lbd_neon)));
#endif  // ARCH_AARCH64

}  // namespace
