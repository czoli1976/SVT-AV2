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

#include <memory>

#include "gtest/gtest.h"
#include "av2/common/cost.h"
#include "av2/common/entropy_inits_mv.h"
#include "av2/common/entropymv.h"
#include "av2/encoder/block.h"
#include "av2/encoder/encodemv.h"
#include "random.h"

using svt_av2_test_tool::SVTRandom;

namespace {

int symbol_cost(const avm_cdf_prob *cdf, int symbol, int nsymbs) {
    int costs[16];
    svt_av2_cost_tokens_from_cdf(costs, cdf, nsymbs, NULL);
    return costs[symbol];
}

// Adds up the cost of the symbols that code shell_index
int shell_index_cost(const nmv_context &ctx, int precision, int shell_index) {
    int offset, num_class_0, num_class_1;
    const int shell_class =
        get_shell_class_with_precision(shell_index, &offset);
    split_num_shell_class(
        get_default_num_shell_class((MvSubpelPrecision)precision),
        &num_class_0,
        &num_class_1);
    const int set = shell_class >= num_class_0;
    int cost = symbol_cost(ctx.joint_shell_set_cdf, set, 2);
    if (!set) {
        cost += symbol_cost(ctx.joint_shell_class_cdf_0[precision],
                            shell_class,
                            FIRST_SHELL_CLASS);
    } else {
        int coded_class = shell_class;
        if (precision == MV_PRECISION_ONE_EIGHTH_PEL) {
            coded_class = get_map_shell_class(shell_class);
            if (shell_class >= MAX_NUM_SHELL_CLASS - 2)
                cost += symbol_cost(ctx.joint_shell_last_two_classes_cdf,
                                    shell_class == MAX_NUM_SHELL_CLASS - 1,
                                    2);
        }
        cost += symbol_cost(ctx.joint_shell_class_cdf_1[precision],
                            coded_class - num_class_0,
                            SECOND_SHELL_CLASS);
    }
    if (shell_class < 2)
        return cost + symbol_cost(ctx.shell_offset_low_class_cdf[shell_class],
                                  offset,
                                  2);
    if (shell_class == 2) {
        // Truncated unary, up to 3 bits. Only the first one has a context.
        cost += symbol_cost(ctx.shell_offset_class2_cdf, offset != 0, 2);
        return cost + av2_cost_literal(1) * (offset < 2 ? offset : 2);
    }
    for (int i = 0; i < shell_class; ++i)
        cost += symbol_cost(
            ctx.shell_offset_other_class_cdf[0][i], (offset >> i) & 1, 2);
    return cost;
}

void randomize_context(nmv_context *ctx, SVTRandom *rnd) {
    for (int round = 0; round < 64; ++round) {
        update_cdf(ctx->joint_shell_set_cdf, rnd->Rand8() % 2, 2);
        update_cdf(ctx->joint_shell_last_two_classes_cdf, rnd->Rand8() % 2, 2);
        update_cdf(ctx->shell_offset_class2_cdf, rnd->Rand8() % 2, 2);
        for (int p = 0; p < NUM_MV_PRECISIONS; ++p) {
            update_cdf(ctx->joint_shell_class_cdf_0[p],
                       rnd->Rand8() % FIRST_SHELL_CLASS,
                       FIRST_SHELL_CLASS);
            update_cdf(ctx->joint_shell_class_cdf_1[p],
                       rnd->Rand8() % SECOND_SHELL_CLASS,
                       SECOND_SHELL_CLASS);
        }
        for (int i = 0; i < 2; ++i)
            update_cdf(ctx->shell_offset_low_class_cdf[i], rnd->Rand8() % 2, 2);
        for (int i = 0; i < SHELL_INT_OFFSET_BIT; ++i)
            update_cdf(
                ctx->shell_offset_other_class_cdf[0][i], rnd->Rand8() % 2, 2);
    }
}

TEST(MvCostTableTest, ShellCost) {
    SVTRandom rnd(8, false);
    std::unique_ptr<MvCosts> mv_costs(new MvCosts());
    std::unique_ptr<IntraBCMvCosts> dv_costs(new IntraBCMvCosts());
    for (int sample = 0; sample < 4; ++sample) {
        nmv_context ctx = default_nmv_context;
        randomize_context(&ctx, &rnd);
        for (int p = 0; p < NUM_MV_PRECISIONS; ++p) {
            const MvSubpelPrecision precision = (MvSubpelPrecision)p;
            svt_av2_build_vq_nmv_cost_table(
                mv_costs.get(), &ctx, precision, NULL, 0);
            svt_av2_build_vq_nmv_cost_table(
                NULL, &ctx, precision, dv_costs.get(), 1);
            const int last = (2 * MV_MAX) >> (MV_PRECISION_ONE_EIGHTH_PEL - p);
            for (int i = 0; i <= last; ++i) {
                const int cost = shell_index_cost(ctx, p, i);
                ASSERT_EQ(cost, mv_costs->nmv_joint_shell_cost[p][i])
                    << "precision " << p << " index " << i;
                ASSERT_EQ(cost, dv_costs->dv_joint_shell_cost[p][i])
                    << "precision " << p << " index " << i;
            }
        }
    }
}

}  // namespace
