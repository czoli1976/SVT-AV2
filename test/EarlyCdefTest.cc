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

/*
 * Real-time presets search the CDEF strengths of blocks while others are still
 * coded, and filter the picture on several threads. What each thread does
 * depends on the timing, so the stream must not.
 */

#include <cmath>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "svt_av2_enc.h"

extern "C" int svt_av2_cdef_early_mode;
extern "C" int svt_av2_cdef_apply_mode;

namespace {

constexpr int kFrames = 12;

// A textured picture that moves, with a flat part that stays the same
std::vector<uint8_t> make_picture(int w, int h, int n) {
    std::vector<uint8_t> pic(w * h * 3 / 2, 128);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const double v = 40 * std::sin((x + 3 * n) * 0.11) +
                             40 * std::sin((y - 2 * n) * 0.07) +
                             (((x + n) ^ y) & 15);
            pic[y * w + x] = x < w / 4 ? 90 : (uint8_t)(120 + v);
        }
    }
    for (int i = w * h; i < w * h * 3 / 2; i++) {
        pic[i] = (uint8_t)(128 + 20 * std::sin((i % (w / 2) + 2 * n) * 0.09));
    }
    return pic;
}

// early: svt_av2_cdef_early_mode, threads: svt_av2_cdef_apply_mode
std::vector<uint8_t> encode(int preset, int w, int h, int log2_tiles, int lp,
                            int early, int threads) {
    std::vector<uint8_t> stream;
    SvtComponentType* enc = nullptr;
    SvtAv2EncConfiguration cfg;
    svt_av2_cdef_early_mode = early;
    svt_av2_cdef_apply_mode = threads;
    EXPECT_EQ(svt_av2_enc_init_handle(&enc, &cfg), SVT_ErrorNone);
    cfg.enc_mode = preset;
    cfg.level_of_parallelism = lp;
    cfg.tile_rows = log2_tiles;
    cfg.tile_columns = log2_tiles;
    cfg.source_width = w;
    cfg.source_height = h;
    cfg.frame_rate_numerator = 30;
    cfg.frame_rate_denominator = 1;
    cfg.encoder_bit_depth = 8;
    cfg.pred_structure = LOW_DELAY;
    cfg.rate_control_mode = SVT_AV2_RC_MODE_CBR;
    cfg.target_bit_rate = 500 * 1000;
    cfg.intra_period_length = -1;
    cfg.rtc = 1;
    cfg.hierarchical_levels = 0;
    EXPECT_EQ(svt_av2_enc_set_parameter(enc, &cfg), SVT_ErrorNone);
    EXPECT_EQ(svt_av2_enc_init(enc), SVT_ErrorNone);
    for (int n = 0; n <= kFrames; n++) {
        SvtBufferHeaderType in = {};
        in.size = sizeof(in);
        in.pic_type = n ? SVT_AV2_INVALID_PICTURE : SVT_AV2_KEY_PICTURE;
        std::vector<uint8_t> pic;
        SvtIOFormat io = {};
        if (n < kFrames) {
            pic = make_picture(w, h, n);
            io.luma = pic.data();
            io.cb = io.luma + w * h;
            io.cr = io.cb + w * h / 4;
            io.y_stride = w;
            io.cb_stride = io.cr_stride = w / 2;
            in.n_filled_len = (uint32_t)pic.size();
            in.p_buffer = (uint8_t*)&io;
            in.pts = n;
        } else {
            in.flags = SVT_BUFFERFLAG_EOS;
        }
        EXPECT_EQ(svt_av2_enc_send_picture(enc, &in), SVT_ErrorNone);
    }
    for (bool end = false; !end;) {
        SvtBufferHeaderType* out = nullptr;
        const SvtErrorType err = svt_av2_enc_get_packet(enc, &out, 1);
        if (err != SVT_ErrorNone || !out) {
            ADD_FAILURE() << "get_packet " << err;
            break;
        }
        stream.insert(
            stream.end(), out->p_buffer, out->p_buffer + out->n_filled_len);
        end = out->flags & SVT_BUFFERFLAG_EOS;
        svt_av2_enc_release_out_buffer(&out);
    }
    svt_av2_enc_deinit(enc);
    svt_av2_enc_deinit_handle(enc);
    svt_av2_cdef_early_mode = 0;
    svt_av2_cdef_apply_mode = 0;
    return stream;
}

// preset, width, height, log2 of the tile rows and columns, lp
using Param = std::tuple<int, int, int, int, int>;

class CdefThreadsTest : public ::testing::TestWithParam<Param> {
  protected:
    std::vector<uint8_t> run(int early, int threads) {
        int preset, w, h, tiles, lp;
        std::tie(preset, w, h, tiles, lp) = GetParam();
        return encode(preset, w, h, tiles, lp, early, threads);
    }
};

// Search early: never, when a thread is idle, as soon as possible, at random
TEST_P(CdefThreadsTest, EarlySearchSameStream) {
    const std::vector<uint8_t> never = run(1, 1);
    ASSERT_GT(never.size(), 100u);
    for (const int early : {0, 2, 3, 3}) {
        EXPECT_EQ(never, run(early, 1)) << "early " << early;
    }
}

// Filter with one thread, the normal choice, two and more than there are rows
TEST_P(CdefThreadsTest, FilterSameStream) {
    const std::vector<uint8_t> one = run(1, 1);
    ASSERT_GT(one.size(), 100u);
    for (const int threads : {0, 2, 6, 64}) {
        EXPECT_EQ(one, run(1, threads)) << "threads " << threads;
    }
    EXPECT_EQ(one, run(3, 6)) << "both";
}

INSTANTIATE_TEST_SUITE_P(
    Rtc, CdefThreadsTest,
    ::testing::Values(Param(12, 360, 640, 1, 3), Param(13, 360, 640, 1, 3),
                      Param(12, 642, 362, 1, 2), Param(13, 642, 362, 1, 4),
                      Param(12, 1280, 720, 1, 5), Param(13, 1280, 720, 1, 3)));

}  // namespace
