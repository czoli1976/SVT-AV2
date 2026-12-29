/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at https://www.aomedia.org/license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */

#include <string.h>
#include <vector>
#include "gtest/gtest.h"
#include "avm_compat/av2/common/av2_common_int.h"
#include "avm_compat/av2/common/entropymode.h"
#include "avm_compat/av2/common/tile_common.h"
#include "svt_av2_enc.h"
extern "C" {
#include "enc_handle.h"
}

namespace {

CommonTileParams Layout(int width, int height, int mib_size_log2,
                        int seq_mib_size_log2, int log2_cols, int log2_rows) {
    CommonTileParams tiles;
    memset(&tiles, 0, sizeof(tiles));
    svt_av2_set_uniform_tiles(&tiles,
                              ((height + 7) & ~7) >> 2,
                              ((width + 7) & ~7) >> 2,
                              mib_size_log2,
                              seq_mib_size_log2,
                              log2_cols,
                              log2_rows);
    return tiles;
}

class Fnv1a {
  public:
    void add(int value) {
        for (int i = 0; i < 4; i++) {
            hash_ = (hash_ ^ ((value >> (8 * i)) & 255)) * 16777619u;
        }
    }
    uint32_t get() const {
        return hash_;
    }

  private:
    uint32_t hash_ = 2166136261u;
};

// All sizes from 64x64 to 4096x2304 in steps of 40, with 0 to 6 as the log2 of
// the tile columns and rows. The hashes come from av2_calculate_tile_cols() and
// av2_calculate_tile_rows() of AVM v1.0.0.
TEST(TileLayoutTest, MatchesAvm) {
    const struct {
        int mib_size_log2, seq_mib_size_log2;
        uint32_t hash;
    } expected[] = {{4, 4, 0xd67c4925u},
                    {4, 5, 0x10f8aca8u},
                    {5, 5, 0x7c7382c6u},
                    {5, 6, 0x42c365fbu},
                    {6, 6, 0xf2995f19u}};
    for (const auto& e : expected) {
        Fnv1a hash;
        for (int width = 64; width <= 4096; width += 40) {
            for (int height = 64; height <= 2304; height += 40) {
                for (int cols = 0; cols <= 6; cols++) {
                    for (int rows = 0; rows <= 6; rows++) {
                        const CommonTileParams t = Layout(width,
                                                          height,
                                                          e.mib_size_log2,
                                                          e.seq_mib_size_log2,
                                                          cols,
                                                          rows);
                        hash.add(t.cols);
                        hash.add(t.rows);
                        hash.add(t.log2_cols);
                        hash.add(t.log2_rows);
                        hash.add(t.width);
                        hash.add(t.height);
                        for (int i = 0; i <= t.cols; i++) {
                            hash.add(t.col_start_sb[i]);
                        }
                        for (int i = 0; i <= t.rows; i++) {
                            hash.add(t.row_start_sb[i]);
                        }
                    }
                }
            }
        }
        EXPECT_EQ(hash.get(), e.hash)
            << "superblock " << (4 << e.mib_size_log2) << ", in the sequence "
            << (4 << e.seq_mib_size_log2);
    }
}

// A partial superblock at the edge belongs to the last tile
TEST(TileLayoutTest, CommonSizes) {
    const struct {
        int width, height, log2_cols, log2_rows;
        std::vector<int> cols, rows;
    } expected[] = {{640, 360, 1, 1, {0, 5, 10}, {0, 3, 6}},
                    {960, 540, 1, 1, {0, 8, 15}, {0, 4, 9}},
                    {1280, 720, 1, 1, {0, 10, 20}, {0, 6, 12}},
                    {1280, 720, 2, 1, {0, 5, 10, 15, 20}, {0, 6, 12}},
                    {1920, 1080, 2, 1, {0, 8, 16, 23, 30}, {0, 8, 17}}};
    for (const auto& e : expected) {
        const CommonTileParams t =
            Layout(e.width, e.height, 4, 4, e.log2_cols, e.log2_rows);
        EXPECT_EQ(std::vector<int>(t.col_start_sb, t.col_start_sb + t.cols + 1),
                  e.cols)
            << e.width;
        EXPECT_EQ(std::vector<int>(t.row_start_sb, t.row_start_sb + t.rows + 1),
                  e.rows)
            << e.height;
    }
}

struct RtcTiles {
    uint32_t width, height;
    int rows, cols;
};

// Tiles of real-time encoding when the application sets none
TEST(RtcTilesTest, SizesAndThreads) {
    const RtcTiles sizes[] = {
        // common sizes
        {180, 320, 2, 1},
        {320, 180, 1, 2},
        {270, 480, 2, 2},
        {360, 640, 4, 1},
        {640, 360, 2, 2},
        {480, 640, 4, 1},
        {540, 960, 2, 2},
        {960, 540, 2, 2},
        {720, 1280, 2, 2},
        {1280, 720, 2, 2},
        {1080, 1920, 2, 2},
        {1920, 1080, 2, 2},
        {3840, 2160, 2, 2},
        // the limits: 4 rows below a width of 512, from a height of 512
        {511, 512, 4, 1},
        {511, 511, 2, 2},
        {512, 640, 2, 2},
        {510, 640, 4, 1},
        {360, 510, 2, 2},
        {640, 511, 2, 2},
        // very small, odd and narrow sizes
        {64, 64, 1, 1},
        {160, 90, 1, 1},
        {255, 255, 1, 1},
        {256, 256, 2, 2},
        {255, 256, 2, 1},
        {256, 255, 1, 2},
        {642, 362, 2, 2},
        {363, 641, 4, 1},
        {64, 2048, 4, 1},
        {2048, 64, 1, 2},
    };
    for (const RtcTiles& s : sizes) {
        for (uint32_t lp = 1; lp <= 6; lp++) {
            int32_t rows = -1, cols = -1;
            svt_aom_get_rtc_tiles(s.width, s.height, lp, &rows, &cols);
            EXPECT_EQ(1 << rows, lp == 1 ? 1 : s.rows)
                << s.width << "x" << s.height << " lp " << lp;
            EXPECT_EQ(1 << cols, lp == 1 ? 1 : s.cols)
                << s.width << "x" << s.height << " lp " << lp;
        }
    }
}

// The edges move to whole superblocks: the count must stay and no tile may get
// a side of less than 2 superblocks of 64, the last one can be cut by the edge
TEST(RtcTilesTest, EdgesOnSuperblocks) {
    for (int width = 64; width <= 2048; width += 14) {
        for (int height = 64; height <= 2048; height += 14) {
            int32_t rows, cols;
            svt_aom_get_rtc_tiles(width, height, 3, &rows, &cols);
            const CommonTileParams t = Layout(width, height, 4, 4, cols, rows);
            ASSERT_EQ(t.cols, 1 << cols) << width << "x" << height;
            ASSERT_EQ(t.rows, 1 << rows) << width << "x" << height;
            for (int i = 0; i < t.cols && t.cols > 1; i++) {
                ASSERT_GE(t.col_start_sb[i + 1] - t.col_start_sb[i], 2)
                    << width << "x" << height;
            }
            for (int i = 0; i < t.rows && t.rows > 1; i++) {
                ASSERT_GE(t.row_start_sb[i + 1] - t.row_start_sb[i], 2)
                    << width << "x" << height;
            }
        }
    }
}

// What the application sets wins, also a single tile
TEST(RtcTilesTest, OnlyWhenNotSet) {
    const struct {
        int rtc, lp, rows, cols, expected_rows, expected_cols;
    } cases[] = {{1, 3, -1, -1, 1, 1},
                 {1, 6, -1, -1, 1, 1},
                 {1, 1, -1, -1, 0, 0},
                 {0, 3, -1, -1, 0, 0},
                 {1, 3, 0, 0, 0, 0},
                 {1, 3, 0, -1, 0, 0},
                 {1, 3, -1, 0, 0, 0},
                 {1, 3, 2, -1, 2, 0},
                 {1, 4, 1, 1, 1, 1}};
    for (const auto& c : cases) {
        SvtComponentType* enc = nullptr;
        SvtAv2EncConfiguration cfg;
        ASSERT_EQ(svt_av2_enc_init_handle(&enc, &cfg), SVT_ErrorNone);
        EXPECT_EQ(cfg.tile_rows, -1);
        EXPECT_EQ(cfg.tile_columns, -1);
        cfg.source_width = 1280;
        cfg.source_height = 720;
        cfg.encoder_bit_depth = 8;
        cfg.enc_mode = 11;
        cfg.pred_structure = LOW_DELAY;
        cfg.rate_control_mode = SVT_AV2_RC_MODE_CBR;
        cfg.target_bit_rate = 1000000;
        cfg.hierarchical_levels = 0;
        cfg.rtc = c.rtc;
        cfg.level_of_parallelism = c.lp;
        cfg.tile_rows = c.rows;
        cfg.tile_columns = c.cols;
        // The second time the encoder must not take its own choice for a
        // setting
        for (int i = 0; i < 2; i++) {
            ASSERT_EQ(svt_av2_enc_set_parameter(enc, &cfg), SVT_ErrorNone);
            const SvtAv2EncConfiguration& used =
                static_cast<EncHandle*>(enc->p_component_private)
                    ->scs_instance->scs->static_config;
            EXPECT_EQ(used.tile_rows, c.expected_rows)
                << "rtc " << c.rtc << " lp " << c.lp << " rows " << c.rows;
            EXPECT_EQ(used.tile_columns, c.expected_cols)
                << "rtc " << c.rtc << " lp " << c.lp << " cols " << c.cols;
        }
        svt_av2_enc_deinit_handle(enc);
    }
}

// The average of 8 tiles must cover every table that the shift covers, also
// when the tiles differ
TEST(TileCdfTest, AverageCoversEveryTable) {
    const size_t size = sizeof(FRAME_CONTEXT) / sizeof(uint16_t);
    std::vector<uint16_t> tile[8], shifted(size), sum(size);
    for (int t = 0; t < 8; t++) {
        for (size_t i = 0; i < size; i++) {
            tile[t].push_back(
                (uint16_t)(((i * 2654435761u + t * 7919u) >> 7 & 32767) | 8));
        }
    }
    const auto ctx = [](std::vector<uint16_t> &v) {
        return reinterpret_cast<FRAME_CONTEXT *>(v.data());
    };
    shifted = tile[0];
    svt_av2_shift_cdf_symbols(ctx(shifted), 3);
    sum = shifted;
    for (int t = 1; t < 8; t++) {
        svt_av2_cumulative_avg_cdf_symbols(ctx(sum), ctx(tile[t]), 3);
    }
    size_t averaged = 0;
    for (size_t i = 0; i < size; i++) {
        uint16_t expected = tile[0][i];
        if (shifted[i] != tile[0][i]) {
            averaged++;
            expected = 0;
            for (int t = 0; t < 8; t++) {
                expected += tile[t][i] >> 3;
            }
        }
        ASSERT_EQ(sum[i], expected) << "entry " << i;
    }
    EXPECT_GT(averaged, size / 2);
}

}  // namespace
