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
 * @file RtcApiTest.cc
 *
 * @brief Encodes with the RTC mode, and checks the settings that it refuses
 *
 ******************************************************************************/

#include <stdint.h>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "svt_av2_enc.h"

namespace {

constexpr uint32_t kWidth = 320;
constexpr uint32_t kHeight = 180;
constexpr uint32_t kFrames = 30;

class Encoder {
  public:
    ~Encoder() {
        if (initialized_)
            svt_av2_enc_deinit(handle_);
        if (handle_)
            svt_av2_enc_deinit_handle(handle_);
    }

    void create(int8_t preset) {
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init_handle(&handle_, &config));
        default_bit_rate = config.target_bit_rate;
        config.source_width = kWidth;
        config.source_height = kHeight;
        config.frame_rate_numerator = 30;
        config.frame_rate_denominator = 1;
        config.encoder_bit_depth = 8;
        config.encoder_color_format = SVT_YUV420;
        config.enc_mode = preset;
        config.rtc = true;
        config.pred_structure = LOW_DELAY;
        config.rate_control_mode = SVT_AV2_RC_MODE_CBR;
        config.target_bit_rate = 200000;
        config.intra_period_length = -1;
        config.level_of_parallelism = 2;
    }

    SvtErrorType set_parameter() {
        return svt_av2_enc_set_parameter(handle_, &config);
    }

    // One packet per picture. eos_private is sent with the end of stream.
    void encode(std::vector<std::vector<uint8_t>> *packets,
                SvtPrivDataNode *eos_private = nullptr,
                uint32_t frames = kFrames) {
        const uint32_t width = config.source_width;
        const uint32_t height = config.source_height;
        ASSERT_EQ(SVT_ErrorNone, set_parameter());
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init(handle_));
        initialized_ = true;
        std::vector<uint8_t> luma(width * height);
        std::vector<uint8_t> chroma(width * height / 4, 128);
        SvtIOFormat frame{};
        frame.luma = luma.data();
        frame.cb = frame.cr = chroma.data();
        frame.y_stride = width;
        frame.cb_stride = frame.cr_stride = width / 2;
        for (uint32_t n = 0; n < frames; ++n) {
            for (uint32_t y = 0; y < height; ++y)
                for (uint32_t x = 0; x < width; ++x)
                    luma[y * width + x] =
                        (uint8_t)(((x + 2 * n) ^ (y + n)) & 0x3f) + 90;
            SvtBufferHeaderType input{};
            input.size = sizeof(input);
            input.p_buffer = reinterpret_cast<uint8_t *>(&frame);
            input.n_filled_len = width * height * 3 / 2;
            input.pts = n;
            input.pic_type = SVT_AV2_INVALID_PICTURE;
            ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle_, &input));
            SvtBufferHeaderType *packet = nullptr;
            ASSERT_EQ(SVT_ErrorNone,
                      svt_av2_enc_get_packet(handle_, &packet, 0));
            ASSERT_NE(nullptr, packet);
            EXPECT_EQ((int64_t)n, packet->pts);
            packets->emplace_back(packet->p_buffer,
                                  packet->p_buffer + packet->n_filled_len);
            svt_av2_enc_release_out_buffer(&packet);
        }
        SvtBufferHeaderType eos{};
        eos.size = sizeof(eos);
        eos.flags = SVT_BUFFERFLAG_EOS;
        eos.pic_type =
            eos_private ? SVT_AV2_KEY_PICTURE : SVT_AV2_INVALID_PICTURE;
        eos.p_app_private = eos_private;
        ASSERT_EQ(eos_private ? SVT_ErrorBadParameter : SVT_ErrorNone,
                  svt_av2_enc_send_picture(handle_, &eos));
        for (bool done = false; !done;) {
            SvtBufferHeaderType *packet = nullptr;
            ASSERT_EQ(SVT_ErrorNone,
                      svt_av2_enc_get_packet(handle_, &packet, 1));
            ASSERT_NE(nullptr, packet);
            done = packet->flags & SVT_BUFFERFLAG_EOS;
            svt_av2_enc_release_out_buffer(&packet);
        }
    }

    SvtAv2EncConfiguration config{};
    uint32_t default_bit_rate = 0;

  private:
    SvtComponentType *handle_ = nullptr;
    bool initialized_ = false;
};

class RtcPresetTest : public ::testing::TestWithParam<int> {};

TEST_P(RtcPresetTest, OnePacketPerPicture) {
    Encoder encoder;
    ASSERT_NO_FATAL_FAILURE(encoder.create((int8_t)GetParam()));
    std::vector<std::vector<uint8_t>> packets;
    ASSERT_NO_FATAL_FAILURE(encoder.encode(&packets));
    ASSERT_EQ(kFrames, packets.size());
    for (const std::vector<uint8_t> &packet : packets)
        EXPECT_FALSE(packet.empty());
}

INSTANTIATE_TEST_SUITE_P(Rtc, RtcPresetTest, ::testing::Range(7, 13));

// Columns and rows of tiles, log2
class RtcThreadsTest
    : public ::testing::TestWithParam<std::pair<int32_t, int32_t>> {};

TEST_P(RtcThreadsTest, SameOutputAtEveryLevelOfParallelism) {
    std::vector<std::vector<uint8_t>> expected;
    for (uint32_t lp = 2; lp <= 6; ++lp) {
        Encoder encoder;
        ASSERT_NO_FATAL_FAILURE(encoder.create(12));
        encoder.config.tile_columns = GetParam().first;
        encoder.config.tile_rows = GetParam().second;
        encoder.config.level_of_parallelism = lp;
        std::vector<std::vector<uint8_t>> packets;
        ASSERT_NO_FATAL_FAILURE(encoder.encode(&packets));
        if (lp == 2)
            expected = packets;
        else
            EXPECT_TRUE(expected == packets) << "level of parallelism " << lp;
    }
}

INSTANTIATE_TEST_SUITE_P(Tiles, RtcThreadsTest,
                         ::testing::Values(std::make_pair(0, 0),
                                           std::make_pair(1, 0),
                                           std::make_pair(0, 1),
                                           std::make_pair(1, 1)));

// More rows of superblocks in a tile than the scheduler has bits
TEST(RtcTilesTest, MoreThan64SuperblockRows) {
    Encoder encoder;
    ASSERT_NO_FATAL_FAILURE(encoder.create(12));
    encoder.config.source_width = 256;
    encoder.config.source_height = 68 * 64;
    encoder.config.tile_columns = 1;
    std::vector<std::vector<uint8_t>> packets;
    ASSERT_NO_FATAL_FAILURE(encoder.encode(&packets, nullptr, 3));
    EXPECT_EQ(3u, packets.size());
}

TEST(RtcSettingsTest, HierarchicalLevelsCanBeSetAgain) {
    std::vector<std::vector<uint8_t>> expected, packets;
    for (const bool flat_first : {false, true}) {
        Encoder encoder;
        ASSERT_NO_FATAL_FAILURE(encoder.create(12));
        if (flat_first) {
            encoder.config.hierarchical_levels = 0;
            ASSERT_EQ(SVT_ErrorNone, encoder.set_parameter());
        }
        encoder.config.hierarchical_levels = 2;
        ASSERT_NO_FATAL_FAILURE(
            encoder.encode(flat_first ? &packets : &expected));
    }
    EXPECT_TRUE(expected == packets);
}

// The change is refused, and the stream still ends
TEST(RtcSettingsTest, RefusesResolutionChangeWithEndOfStream) {
    SvtAv2InputPicDef size{};
    size.input_luma_width = kWidth / 2;
    size.input_luma_height = kHeight / 2;
    SvtPrivDataNode node{};
    node.node_type = RES_CHANGE_EVENT;
    node.data = &size;
    node.size = sizeof(size);
    Encoder encoder;
    ASSERT_NO_FATAL_FAILURE(encoder.create(12));
    std::vector<std::vector<uint8_t>> packets;
    ASSERT_NO_FATAL_FAILURE(encoder.encode(&packets, &node));
    EXPECT_EQ(kFrames, packets.size());
}

TEST(RtcSettingsTest, RefusesWhatItDoesNotSupport) {
    using Change = void (*)(Encoder *);
    const Change changes[] = {
        [](Encoder *e) {
            // CRF refuses any other bit rate, with or without RTC
            e->config.target_bit_rate = e->default_bit_rate;
            e->config.rate_control_mode = SVT_AV2_RC_MODE_CQP_OR_CRF;
        },
        [](Encoder *e) { e->config.encoder_bit_depth = 10; },
        [](Encoder *e) {
            e->config.intra_refresh_type = SVT_AV2_FWDKF_REFRESH;
            e->config.hierarchical_levels = 2;
        },
    };
    for (const Change change : changes) {
        Encoder encoder;
        ASSERT_NO_FATAL_FAILURE(encoder.create(9));
        change(&encoder);
        EXPECT_EQ(SVT_ErrorBadParameter, encoder.set_parameter());
    }
}

}  // namespace
