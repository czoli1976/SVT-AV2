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

#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "svt_av2_enc.h"

extern "C" int svt_av2_cdef_early_mode;
extern "C" int svt_av2_cdef_apply_mode;

namespace {

constexpr int kClipFrames = 12;

std::vector<uint8_t> make_cdef_clip_frame(int width, int height, int frame) {
    const int chroma_w = width >= 2 ? width / 2 : 1;
    std::vector<uint8_t> frame_bytes(static_cast<size_t>(width) * height * 3 / 2, 128);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int sample = 72 + ((x * 9 + y * 5 + frame * 13) & 47);
            frame_bytes[static_cast<size_t>(y) * width + x] =
                static_cast<uint8_t>(x < width / 5 ? 88 : sample);
        }
    }
    uint8_t* chroma = frame_bytes.data() + static_cast<size_t>(width) * height;
    const int chroma_samples = width * height / 2;
    for (int i = 0; i < chroma_samples; ++i) {
        chroma[i] = static_cast<uint8_t>(104 + ((i + frame * 3) % chroma_w));
    }
    return frame_bytes;
}

std::vector<uint8_t> encode_cdef_clip(int preset, int width, int height, int log2_tiles,
                                      int parallelism, int early, int threads) {
    svt_av2_cdef_early_mode = early;
    svt_av2_cdef_apply_mode = threads;

    SvtComponentType* encoder = nullptr;
    SvtAv2EncConfiguration config{};
    EXPECT_EQ(svt_av2_enc_init_handle(&encoder, &config), SVT_ErrorNone);
    config.source_width = width;
    config.source_height = height;
    config.frame_rate_numerator = 30;
    config.frame_rate_denominator = 1;
    config.encoder_bit_depth = 8;
    config.enc_mode = preset;
    config.level_of_parallelism = parallelism;
    config.tile_rows = log2_tiles;
    config.tile_columns = log2_tiles;
    config.pred_structure = LOW_DELAY;
    config.rate_control_mode = SVT_AV2_RC_MODE_CBR;
    config.target_bit_rate = 500 * 1000;
    config.intra_period_length = -1;
    config.rtc = 1;
    config.hierarchical_levels = 0;
    EXPECT_EQ(svt_av2_enc_set_parameter(encoder, &config), SVT_ErrorNone);
    EXPECT_EQ(svt_av2_enc_init(encoder), SVT_ErrorNone);

    const int chroma_w = width >= 2 ? width / 2 : 1;
    for (int frame = 0; frame < kClipFrames; ++frame) {
        std::vector<uint8_t> pixels = make_cdef_clip_frame(width, height, frame);
        SvtIOFormat picture{};
        picture.luma = pixels.data();
        picture.cb = picture.luma + width * height;
        picture.cr = picture.cb + width * height / 4;
        picture.y_stride = width;
        picture.cb_stride = chroma_w;
        picture.cr_stride = chroma_w;

        SvtBufferHeaderType input{};
        input.size = sizeof(input);
        input.pic_type = frame ? SVT_AV2_INVALID_PICTURE : SVT_AV2_KEY_PICTURE;
        input.n_filled_len = static_cast<uint32_t>(pixels.size());
        input.p_buffer = reinterpret_cast<uint8_t*>(&picture);
        input.pts = frame;
        EXPECT_EQ(svt_av2_enc_send_picture(encoder, &input), SVT_ErrorNone);
    }

    SvtBufferHeaderType eos{};
    eos.size = sizeof(eos);
    eos.flags = SVT_BUFFERFLAG_EOS;
    eos.pic_type = SVT_AV2_INVALID_PICTURE;
    EXPECT_EQ(svt_av2_enc_send_picture(encoder, &eos), SVT_ErrorNone);

    std::vector<uint8_t> bitstream;
    for (bool finished = false; !finished;) {
        SvtBufferHeaderType* packet = nullptr;
        const SvtErrorType status = svt_av2_enc_get_packet(encoder, &packet, 1);
        if (status != SVT_ErrorNone || packet == nullptr) {
            ADD_FAILURE() << "get_packet " << status;
            break;
        }
        bitstream.insert(bitstream.end(), packet->p_buffer,
                         packet->p_buffer + packet->n_filled_len);
        finished = (packet->flags & SVT_BUFFERFLAG_EOS) != 0;
        svt_av2_enc_release_out_buffer(&packet);
    }

    svt_av2_enc_deinit(encoder);
    svt_av2_enc_deinit_handle(encoder);
    svt_av2_cdef_early_mode = 0;
    svt_av2_cdef_apply_mode = 0;
    return bitstream;
}

using ClipParam = std::tuple<int, int, int, int, int>;

class CdefThreadsTest : public ::testing::TestWithParam<ClipParam> {
  protected:
    std::vector<uint8_t> run(int early, int threads) {
        int preset, width, height, tiles, parallelism;
        std::tie(preset, width, height, tiles, parallelism) = GetParam();
        return encode_cdef_clip(preset, width, height, tiles, parallelism, early, threads);
    }
};

TEST_P(CdefThreadsTest, EarlySearchSameStream) {
    const std::vector<uint8_t> never = run(1, 1);
    ASSERT_GT(never.size(), 100u);
    for (const int early : {0, 2, 3, 3}) {
        EXPECT_EQ(never, run(early, 1)) << "early " << early;
    }
}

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
    ::testing::Values(ClipParam(12, 360, 640, 1, 3), ClipParam(13, 360, 640, 1, 3),
                      ClipParam(12, 642, 362, 1, 2), ClipParam(13, 642, 362, 1, 4),
                      ClipParam(12, 1280, 720, 1, 5), ClipParam(13, 1280, 720, 1, 3)));

}  // namespace
