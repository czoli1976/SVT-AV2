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
 * @file Nv12InputApiTest.cc
 *
 * @brief Verifies NV12 bi-planar input produces bit-exact output matching
 *        planar I420 input across RTC and regular modes, padded strides, and
 *        odd/unaligned dimensions, and validates error handling.
 *
 ******************************************************************************/

#include <algorithm>
#include <stdint.h>
#include <vector>

#include "gtest/gtest.h"
#include "svt_av2_enc.h"

namespace {

struct EncodedStream {
    std::vector<std::vector<uint8_t>> packets;
};

static void fill_synthetic_yuv(uint32_t width, uint32_t height, uint32_t frame_idx,
                               std::vector<uint8_t> *y_out,
                               std::vector<uint8_t> *u_out,
                               std::vector<uint8_t> *v_out) {
    const uint32_t cw = (width + 1) >> 1;
    const uint32_t ch = (height + 1) >> 1;
    y_out->resize(static_cast<size_t>(width) * height);
    u_out->resize(static_cast<size_t>(cw) * ch);
    v_out->resize(static_cast<size_t>(cw) * ch);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            (*y_out)[static_cast<size_t>(y) * width + x] =
                static_cast<uint8_t>(((x * 3 + frame_idx * 5) ^ (y * 2 + frame_idx)) & 0x7f) + 64;
        }
    }
    for (uint32_t y = 0; y < ch; ++y) {
        for (uint32_t x = 0; x < cw; ++x) {
            (*u_out)[static_cast<size_t>(y) * cw + x] =
                static_cast<uint8_t>(((x * 5 + y * 3 + frame_idx * 7) & 0x7f) + 64);
            (*v_out)[static_cast<size_t>(y) * cw + x] =
                static_cast<uint8_t>(((x * 7 + y * 11 + frame_idx * 3) & 0x7f) + 64);
        }
    }
}

static void encode_clip(uint32_t width, uint32_t height, uint32_t frames,
                        int8_t preset, bool rtc, SvtInputLayout layout,
                        uint32_t extra_y_pad, uint32_t extra_uv_pad,
                        EncodedStream *out) {
    SvtComponentType *handle = nullptr;
    SvtAv2EncConfiguration config{};
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init_handle(&handle, &config));
    config.source_width = width;
    config.source_height = height;
    config.frame_rate_numerator = 30;
    config.frame_rate_denominator = 1;
    config.encoder_bit_depth = SVT_EIGHT_BIT;
    config.encoder_color_format = SVT_YUV420;
    config.input_layout = layout;
    config.enc_mode = preset;
    config.level_of_parallelism = 2;
    if (rtc) {
        config.rtc = true;
        config.pred_structure = LOW_DELAY;
        config.rate_control_mode = SVT_AV2_RC_MODE_CBR;
        config.target_bit_rate = 300000;
        config.intra_period_length = -1;
    } else {
        config.pred_structure = RANDOM_ACCESS;
        config.rate_control_mode = SVT_AV2_RC_MODE_CQP_OR_CRF;
        config.qp = 40;
    }
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_set_parameter(handle, &config));
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init(handle));

    const uint32_t cw = (width + 1) >> 1;
    const uint32_t ch = (height + 1) >> 1;
    const uint32_t y_stride = width + extra_y_pad;
    const uint32_t u_stride = cw + extra_uv_pad;
    const uint32_t uv_stride = cw * 2 + extra_uv_pad;
    const uint32_t filled_len = width * height + 2 * cw * ch;

    std::vector<uint8_t> y_tight, u_tight, v_tight;
    std::vector<uint8_t> y_buf(static_cast<size_t>(y_stride) * height, 0xCC);
    std::vector<uint8_t> u_buf(static_cast<size_t>(u_stride) * ch, 0xDD);
    std::vector<uint8_t> v_buf(static_cast<size_t>(u_stride) * ch, 0xEE);
    std::vector<uint8_t> uv_buf(static_cast<size_t>(uv_stride) * ch, 0xFF);

    for (uint32_t n = 0; n < frames; ++n) {
        fill_synthetic_yuv(width, height, n, &y_tight, &u_tight, &v_tight);
        for (uint32_t row = 0; row < height; ++row) {
            std::copy_n(&y_tight[static_cast<size_t>(row) * width], width,
                        &y_buf[static_cast<size_t>(row) * y_stride]);
        }

        SvtIOFormat pic{};
        pic.luma = y_buf.data();
        pic.y_stride = y_stride;
        if (layout == SVT_INPUT_LAYOUT_NV12 || layout == SVT_INPUT_LAYOUT_NV21) {
            const bool swap_uv = (layout == SVT_INPUT_LAYOUT_NV21);
            for (uint32_t row = 0; row < ch; ++row) {
                for (uint32_t col = 0; col < cw; ++col) {
                    const size_t src = static_cast<size_t>(row) * cw + col;
                    const size_t dst = static_cast<size_t>(row) * uv_stride + col * 2;
                    uv_buf[dst] = swap_uv ? v_tight[src] : u_tight[src];
                    uv_buf[dst + 1] = swap_uv ? u_tight[src] : v_tight[src];
                }
            }
            pic.cb = uv_buf.data();
            pic.cb_stride = uv_stride;
            pic.cr = nullptr;
            pic.cr_stride = 0;
        } else {
            for (uint32_t row = 0; row < ch; ++row) {
                std::copy_n(&u_tight[static_cast<size_t>(row) * cw], cw,
                            &u_buf[static_cast<size_t>(row) * u_stride]);
                std::copy_n(&v_tight[static_cast<size_t>(row) * cw], cw,
                            &v_buf[static_cast<size_t>(row) * u_stride]);
            }
            pic.cb = u_buf.data();
            pic.cr = v_buf.data();
            pic.cb_stride = u_stride;
            pic.cr_stride = u_stride;
        }

        SvtBufferHeaderType input{};
        input.size = sizeof(input);
        input.p_buffer = reinterpret_cast<uint8_t *>(&pic);
        input.n_filled_len = filled_len;
        input.pts = n;
        input.pic_type = SVT_AV2_INVALID_PICTURE;
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &input));

        if (rtc) {
            SvtBufferHeaderType *packet = nullptr;
            ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_get_packet(handle, &packet, 0));
            ASSERT_NE(nullptr, packet);
            out->packets.emplace_back(packet->p_buffer,
                                      packet->p_buffer + packet->n_filled_len);
            svt_av2_enc_release_out_buffer(&packet);
        }
    }

    SvtBufferHeaderType eos{};
    eos.size = sizeof(eos);
    eos.flags = SVT_BUFFERFLAG_EOS;
    eos.pic_type = SVT_AV2_INVALID_PICTURE;
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &eos));

    for (bool done = false; !done;) {
        SvtBufferHeaderType *packet = nullptr;
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_get_packet(handle, &packet, 1));
        ASSERT_NE(nullptr, packet);
        if (packet->n_filled_len > 0) {
            out->packets.emplace_back(packet->p_buffer,
                                      packet->p_buffer + packet->n_filled_len);
        }
        done = (packet->flags & SVT_BUFFERFLAG_EOS) != 0;
        svt_av2_enc_release_out_buffer(&packet);
    }

    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_deinit(handle));
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_deinit_handle(handle));
}

TEST(Nv12InputApiTest, BitExactMatchWithPlanarInRtcMode) {
    for (int8_t preset : {int8_t{12}, int8_t{13}}) {
        EncodedStream planar, nv12, nv21;
        ASSERT_NO_FATAL_FAILURE(encode_clip(
            320, 180, 12, preset, /*rtc=*/true, SVT_INPUT_LAYOUT_PLANAR, 0, 0, &planar));
        ASSERT_NO_FATAL_FAILURE(encode_clip(
            320, 180, 12, preset, /*rtc=*/true, SVT_INPUT_LAYOUT_NV12, 32, 24, &nv12));
        ASSERT_NO_FATAL_FAILURE(encode_clip(
            320, 180, 12, preset, /*rtc=*/true, SVT_INPUT_LAYOUT_NV21, 16, 20, &nv21));
        ASSERT_EQ(12u, planar.packets.size());
        EXPECT_EQ(planar.packets, nv12.packets) << "NV12 preset " << static_cast<int>(preset);
        EXPECT_EQ(planar.packets, nv21.packets) << "NV21 preset " << static_cast<int>(preset);
    }
}

TEST(Nv12InputApiTest, BitExactMatchWithPlanarUnalignedDimensions) {
    // 178x102 exercises chroma width 89 (not a multiple of 16 or 32) and padded strides.
    EncodedStream planar, nv12, nv21;
    ASSERT_NO_FATAL_FAILURE(encode_clip(
        178, 102, 8, /*preset=*/5, /*rtc=*/false, SVT_INPUT_LAYOUT_PLANAR, 14, 11, &planar));
    ASSERT_NO_FATAL_FAILURE(encode_clip(
        178, 102, 8, /*preset=*/5, /*rtc=*/false, SVT_INPUT_LAYOUT_NV12, 22, 19, &nv12));
    ASSERT_NO_FATAL_FAILURE(encode_clip(
        178, 102, 8, /*preset=*/5, /*rtc=*/false, SVT_INPUT_LAYOUT_NV21, 18, 15, &nv21));
    ASSERT_FALSE(planar.packets.empty());
    EXPECT_EQ(planar.packets, nv12.packets);
    EXPECT_EQ(planar.packets, nv21.packets);
}

TEST(Nv12InputApiTest, PerFrameMixedPlanarNv12Nv21BitExactMatch) {
    const uint32_t width = 320;
    const uint32_t height = 180;
    const uint32_t frames = 12;
    const uint32_t cw = width / 2;
    const uint32_t ch = height / 2;

    EncodedStream expected_planar;
    ASSERT_NO_FATAL_FAILURE(encode_clip(
        width, height, frames, /*preset=*/13, /*rtc=*/true, SVT_INPUT_LAYOUT_PLANAR, 0, 0, &expected_planar));

    SvtComponentType *handle = nullptr;
    SvtAv2EncConfiguration config{};
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init_handle(&handle, &config));
    config.source_width = width;
    config.source_height = height;
    config.frame_rate_numerator = 30;
    config.frame_rate_denominator = 1;
    config.encoder_bit_depth = SVT_EIGHT_BIT;
    config.encoder_color_format = SVT_YUV420;
    // Leave default config.input_layout = SVT_INPUT_LAYOUT_PLANAR and override per frame.
    config.enc_mode = 13;
    config.rtc = true;
    config.pred_structure = LOW_DELAY;
    config.rate_control_mode = SVT_AV2_RC_MODE_CBR;
    config.target_bit_rate = 300000;
    config.intra_period_length = -1;
    config.level_of_parallelism = 2;
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_set_parameter(handle, &config));
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init(handle));

    std::vector<std::vector<uint8_t>> mixed_packets;
    std::vector<uint8_t> y, u, v;
    const uint32_t uv_stride = cw * 2 + 16;
    std::vector<uint8_t> uv(static_cast<size_t>(uv_stride) * ch, 0xAB);

    for (uint32_t n = 0; n < frames; ++n) {
        fill_synthetic_yuv(width, height, n, &y, &u, &v);
        SvtIOFormat pic{};
        pic.luma = y.data();
        pic.y_stride = width;

        SvtBufferHeaderType input{};
        input.size = sizeof(input);
        input.p_buffer = reinterpret_cast<uint8_t *>(&pic);
        input.n_filled_len = width * height + 2 * cw * ch;
        input.pts = n;
        input.pic_type = SVT_AV2_INVALID_PICTURE;

        const uint32_t mode = n % 3;
        if (mode == 0) {
            pic.cb = u.data();
            pic.cr = v.data();
            pic.cb_stride = cw;
            pic.cr_stride = cw;
            input.flags = SVT_BUFFERFLAG_INPUT_PLANAR;
        } else {
            const bool nv21 = (mode == 2);
            for (uint32_t row = 0; row < ch; ++row) {
                for (uint32_t col = 0; col < cw; ++col) {
                    const size_t src = static_cast<size_t>(row) * cw + col;
                    const size_t dst = static_cast<size_t>(row) * uv_stride + col * 2;
                    uv[dst] = nv21 ? v[src] : u[src];
                    uv[dst + 1] = nv21 ? u[src] : v[src];
                }
            }
            pic.cb = uv.data();
            pic.cb_stride = uv_stride;
            pic.cr = nullptr;
            input.flags = nv21 ? SVT_BUFFERFLAG_INPUT_NV21 : SVT_BUFFERFLAG_INPUT_NV12;
        }

        // Conflicting per-frame layout flags must be rejected without disturbing the stream.
        if (n == 1) {
            SvtBufferHeaderType bad = input;
            bad.flags = SVT_BUFFERFLAG_INPUT_NV12 | SVT_BUFFERFLAG_INPUT_NV21;
            EXPECT_EQ(SVT_ErrorBadParameter, svt_av2_enc_send_picture(handle, &bad));
        }

        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &input));
        SvtBufferHeaderType *packet = nullptr;
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_get_packet(handle, &packet, 0));
        ASSERT_NE(nullptr, packet);
        EXPECT_EQ(0u, packet->flags & SVT_BUFFERFLAG_INPUT_LAYOUT_MASK);
        mixed_packets.emplace_back(packet->p_buffer, packet->p_buffer + packet->n_filled_len);
        svt_av2_enc_release_out_buffer(&packet);
    }

    SvtBufferHeaderType eos{};
    eos.size = sizeof(eos);
    eos.flags = SVT_BUFFERFLAG_EOS;
    eos.pic_type = SVT_AV2_INVALID_PICTURE;
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &eos));
    for (bool done = false; !done;) {
        SvtBufferHeaderType *packet = nullptr;
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_get_packet(handle, &packet, 1));
        ASSERT_NE(nullptr, packet);
        done = (packet->flags & SVT_BUFFERFLAG_EOS) != 0;
        svt_av2_enc_release_out_buffer(&packet);
    }

    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_deinit(handle));
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_deinit_handle(handle));
    EXPECT_EQ(expected_planar.packets, mixed_packets);
}

TEST(Nv12InputApiTest, RejectsUnsupportedConfigurations) {
    auto try_config = [](void (*mutate)(SvtAv2EncConfiguration *)) {
        SvtComponentType *handle = nullptr;
        SvtAv2EncConfiguration config{};
        EXPECT_EQ(SVT_ErrorNone, svt_av2_enc_init_handle(&handle, &config));
        config.source_width = 128;
        config.source_height = 128;
        config.encoder_bit_depth = SVT_EIGHT_BIT;
        config.encoder_color_format = SVT_YUV420;
        config.input_layout = SVT_INPUT_LAYOUT_NV12;
        mutate(&config);
        SvtErrorType err = svt_av2_enc_set_parameter(handle, &config);
        EXPECT_EQ(SVT_ErrorNone, svt_av2_enc_deinit_handle(handle));
        return err;
    };

    // 10-bit NV12 rejected
    EXPECT_EQ(SVT_ErrorBadParameter, try_config([](SvtAv2EncConfiguration *c) {
                  c->encoder_bit_depth = SVT_TEN_BIT;
              }));
    // 4:2:2 NV12 rejected
    EXPECT_EQ(SVT_ErrorBadParameter, try_config([](SvtAv2EncConfiguration *c) {
                  c->encoder_color_format = SVT_YUV422;
                  c->profile = SVT_PROFILE_MAIN_422_10_IP1;
              }));
    // 4:4:4 NV12 rejected
    EXPECT_EQ(SVT_ErrorBadParameter, try_config([](SvtAv2EncConfiguration *c) {
                  c->encoder_color_format = SVT_YUV444;
                  c->profile = SVT_PROFILE_MAIN_444_10_IP1;
              }));
    // Invalid enum value rejected
    EXPECT_EQ(SVT_ErrorBadParameter, try_config([](SvtAv2EncConfiguration *c) {
                  c->input_layout = static_cast<SvtInputLayout>(3);
              }));
}

TEST(Nv12InputApiTest, ParseParameterAndStrideValidation) {
    SvtComponentType *handle = nullptr;
    SvtAv2EncConfiguration config{};
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init_handle(&handle, &config));
    EXPECT_EQ(SVT_INPUT_LAYOUT_PLANAR, config.input_layout);

    EXPECT_EQ(SVT_ErrorNone, svt_av2_enc_parse_parameter(&config, "input-layout", "nv12"));
    EXPECT_EQ(SVT_INPUT_LAYOUT_NV12, config.input_layout);
    EXPECT_EQ(SVT_ErrorNone, svt_av2_enc_parse_parameter(&config, "input-layout", "nv21"));
    EXPECT_EQ(SVT_INPUT_LAYOUT_NV21, config.input_layout);
    EXPECT_EQ(SVT_ErrorNone, svt_av2_enc_parse_parameter(&config, "input-layout", "planar"));
    EXPECT_EQ(SVT_INPUT_LAYOUT_PLANAR, config.input_layout);
    EXPECT_EQ(SVT_ErrorBadParameter, svt_av2_enc_parse_parameter(&config, "input-layout", "rgb24"));

    config.source_width = 128;
    config.source_height = 128;
    config.encoder_bit_depth = SVT_EIGHT_BIT;
    config.encoder_color_format = SVT_YUV420;
    config.input_layout = SVT_INPUT_LAYOUT_NV12;
    config.rtc = true;
    config.enc_mode = 13;
    config.pred_structure = LOW_DELAY;
    config.rate_control_mode = SVT_AV2_RC_MODE_CBR;
    config.target_bit_rate = 200000;
    config.intra_period_length = -1;
    config.level_of_parallelism = 2;
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_set_parameter(handle, &config));
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init(handle));

    std::vector<uint8_t> y(128 * 128, 128);
    std::vector<uint8_t> uv(128 * 64, 128);
    SvtIOFormat pic{};
    pic.luma = y.data();
    pic.cb = uv.data();
    pic.cr = nullptr;
    pic.y_stride = 128;
    pic.cb_stride = 64;  // too small: NV12 requires >= 128 bytes/row

    SvtBufferHeaderType input{};
    input.size = sizeof(input);
    input.p_buffer = reinterpret_cast<uint8_t *>(&pic);
    input.n_filled_len = 128 * 128 * 3 / 2;
    input.pic_type = SVT_AV2_INVALID_PICTURE;
    EXPECT_EQ(SVT_ErrorBadParameter, svt_av2_enc_send_picture(handle, &input));

    // Missing cb plane rejected
    pic.cb = nullptr;
    pic.cb_stride = 128;
    EXPECT_EQ(SVT_ErrorBadParameter, svt_av2_enc_send_picture(handle, &input));

    // Valid NV12 frame still succeeds after rejected calls
    pic.cb = uv.data();
    EXPECT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &input));
    SvtBufferHeaderType *packet = nullptr;
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_get_packet(handle, &packet, 0));
    ASSERT_NE(nullptr, packet);
    svt_av2_enc_release_out_buffer(&packet);

    SvtBufferHeaderType eos{};
    eos.size = sizeof(eos);
    eos.flags = SVT_BUFFERFLAG_EOS;
    eos.pic_type = SVT_AV2_INVALID_PICTURE;
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &eos));
    for (bool done = false; !done;) {
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_get_packet(handle, &packet, 1));
        ASSERT_NE(nullptr, packet);
        done = (packet->flags & SVT_BUFFERFLAG_EOS) != 0;
        svt_av2_enc_release_out_buffer(&packet);
    }

    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_deinit(handle));
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_deinit_handle(handle));
}

TEST(Nv12InputApiTest, ResChangeEventValidatesPendingStrides) {
    SvtComponentType *handle = nullptr;
    SvtAv2EncConfiguration config{};
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init_handle(&handle, &config));
    config.source_width = 320;
    config.source_height = 184;
    config.frame_rate_numerator = 30;
    config.frame_rate_denominator = 1;
    config.encoder_bit_depth = SVT_EIGHT_BIT;
    config.encoder_color_format = SVT_YUV420;
    config.input_layout = SVT_INPUT_LAYOUT_NV12;
    config.pred_structure = LOW_DELAY;
    config.rtc = false;
    config.tile_columns = 0;
    config.tile_rows = 0;
    config.enc_mode = 5;
    config.tune = 1;
    config.hierarchical_levels = 0;
    config.look_ahead_distance = 0;
    config.recode_loop = 0;
    config.rate_control_mode = SVT_AV2_RC_MODE_CBR;
    config.target_bit_rate = 300000;
    config.intra_period_length = 100;
    config.intra_refresh_type = SVT_AV2_KF_REFRESH;
    config.level_of_parallelism = 2;
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_set_parameter(handle, &config));
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_init(handle));

    auto make_frame = [](uint32_t w, uint32_t h, uint32_t y_stride, uint32_t uv_stride,
                         int64_t pts, SvtAv2PictureType pic_type,
                         std::vector<uint8_t> *y, std::vector<uint8_t> *uv,
                         SvtIOFormat *pic, SvtBufferHeaderType *hdr) {
        y->assign(static_cast<size_t>(y_stride) * h, 100);
        uv->assign(static_cast<size_t>(uv_stride) * (h / 2), 128);
        *pic = SvtIOFormat{};
        pic->luma = y->data();
        pic->cb = uv->data();
        pic->cr = nullptr;
        pic->y_stride = y_stride;
        pic->cb_stride = uv_stride;

        *hdr = SvtBufferHeaderType{};
        hdr->size = sizeof(*hdr);
        hdr->p_buffer = reinterpret_cast<uint8_t *>(pic);
        hdr->n_filled_len = w * h * 3 / 2;
        hdr->pts = pts;
        hdr->pic_type = pic_type;
    };

    std::vector<uint8_t> y, uv;
    SvtIOFormat pic{};
    SvtBufferHeaderType hdr{};
    int64_t pts = 0;

    auto drain_one = [&]() {
        SvtBufferHeaderType *packet = nullptr;
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_get_packet(handle, &packet, 0));
        ASSERT_NE(nullptr, packet);
        EXPECT_GT(packet->n_filled_len, 0u);
        svt_av2_enc_release_out_buffer(&packet);
    };

    // 1. Initial keyframe at 320x184.
    make_frame(320, 184, 320, 320, pts++, SVT_AV2_KEY_PICTURE, &y, &uv, &pic, &hdr);
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &hdr));
    ASSERT_NO_FATAL_FAILURE(drain_one());

    // 2. RES_CHANGE_EVENT to 160x96 with undersized stride for the pending width
    //    (cb_stride=158 < 160) must be rejected BEFORE mutating scs geometry.
    SvtAv2InputPicDef shrink_def{};
    shrink_def.input_luma_width = 160;
    shrink_def.input_luma_height = 96;
    SvtPrivDataNode shrink_node{};
    shrink_node.node_type = RES_CHANGE_EVENT;
    shrink_node.size = sizeof(shrink_def);
    shrink_node.data = &shrink_def;
    make_frame(160, 96, 160, 158, pts, SVT_AV2_KEY_PICTURE, &y, &uv, &pic, &hdr);
    hdr.p_app_private = &shrink_node;
    EXPECT_EQ(SVT_ErrorBadParameter, svt_av2_enc_send_picture(handle, &hdr));

    // 3. Because step 2 did not mutate scs, the encoder's active geometry is still
    //    320x184: a 160-byte stride without RES_CHANGE_EVENT is still rejected,
    //    while a normal 320x184 delta frame encodes and drains cleanly.
    make_frame(160, 96, 160, 160, pts, SVT_AV2_INVALID_PICTURE, &y, &uv, &pic, &hdr);
    EXPECT_EQ(SVT_ErrorBadParameter, svt_av2_enc_send_picture(handle, &hdr));

    make_frame(320, 184, 320, 320, pts++, SVT_AV2_INVALID_PICTURE, &y, &uv, &pic, &hdr);
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &hdr));
    ASSERT_NO_FATAL_FAILURE(drain_one());

    SvtBufferHeaderType eos{};
    eos.size = sizeof(eos);
    eos.flags = SVT_BUFFERFLAG_EOS;
    eos.pic_type = SVT_AV2_INVALID_PICTURE;
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_send_picture(handle, &eos));

    for (bool done = false; !done;) {
        SvtBufferHeaderType *packet = nullptr;
        ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_get_packet(handle, &packet, 1));
        ASSERT_NE(nullptr, packet);
        done = (packet->flags & SVT_BUFFERFLAG_EOS) != 0;
        svt_av2_enc_release_out_buffer(&packet);
    }

    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_deinit(handle));
    ASSERT_EQ(SVT_ErrorNone, svt_av2_enc_deinit_handle(handle));
}

}  // namespace
