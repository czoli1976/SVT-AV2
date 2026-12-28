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

    // One packet per picture, sizes in bytes
    void encode(std::vector<uint32_t> *sizes) {
        ASSERT_EQ(SVT_ErrorNone, set_parameter());
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init(handle_));
        initialized_ = true;
        std::vector<uint8_t> luma(kWidth * kHeight);
        std::vector<uint8_t> chroma(kWidth * kHeight / 4, 128);
        SvtIOFormat frame{};
        frame.luma = luma.data();
        frame.cb = frame.cr = chroma.data();
        frame.y_stride = kWidth;
        frame.cb_stride = frame.cr_stride = kWidth / 2;
        for (uint32_t n = 0; n < kFrames; ++n) {
            for (uint32_t y = 0; y < kHeight; ++y)
                for (uint32_t x = 0; x < kWidth; ++x)
                    luma[y * kWidth + x] =
                        (uint8_t)(((x + 2 * n) ^ (y + n)) & 0x3f) + 90;
            SvtBufferHeaderType input{};
            input.size = sizeof(input);
            input.p_buffer = reinterpret_cast<uint8_t *>(&frame);
            input.n_filled_len = kWidth * kHeight * 3 / 2;
            input.pts = n;
            input.pic_type = SVT_AV2_INVALID_PICTURE;
            ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle_, &input));
            SvtBufferHeaderType *packet = nullptr;
            ASSERT_EQ(SVT_ErrorNone,
                      svt_av2_enc_get_packet(handle_, &packet, 0));
            ASSERT_NE(nullptr, packet);
            EXPECT_EQ((int64_t)n, packet->pts);
            sizes->push_back(packet->n_filled_len);
            svt_av2_enc_release_out_buffer(&packet);
        }
        SvtBufferHeaderType eos{};
        eos.size = sizeof(eos);
        eos.flags = SVT_BUFFERFLAG_EOS;
        eos.pic_type = SVT_AV2_INVALID_PICTURE;
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle_, &eos));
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
    std::vector<uint32_t> sizes;
    ASSERT_NO_FATAL_FAILURE(encoder.encode(&sizes));
    ASSERT_EQ(kFrames, sizes.size());
    for (const uint32_t size : sizes)
        EXPECT_GT(size, 0u);
}

INSTANTIATE_TEST_SUITE_P(Rtc, RtcPresetTest, ::testing::Range(7, 13));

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
