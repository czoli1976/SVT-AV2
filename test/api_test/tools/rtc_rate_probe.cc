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

#include "svt_av2_enc.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// 1280x720, 8-bit 4:2:0. The fields can be in any order, and no C field means
// 4:2:0.
static bool supported_header(const std::string& line) {
    std::istringstream fields(line);
    std::string field;
    if (!(fields >> field) || field != "YUV4MPEG2")
        return false;
    bool width = false, height = false, format = true;
    while (fields >> field) {
        if (field[0] == 'W')
            width = field == "W1280";
        else if (field[0] == 'H')
            height = field == "H720";
        else if (field[0] == 'C')
            format = field == "C420" || field == "C420jpeg" ||
                     field == "C420mpeg2" || field == "C420paldv";
    }
    return width && height && format;
}

// Probe RTC bitrate changes and repeated keys on a supplied 720p Y4M clip.
int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    std::ifstream source(argv[1], std::ios::binary);
    std::string line;
    std::getline(source, line);
    if (!supported_header(line)) {
        std::fprintf(stderr,
                     "The input must be a 1280x720 8-bit 4:2:0 Y4M clip\n");
        return 3;
    }
    constexpr int w = 1280, h = 720, bytes = w * h * 3 / 2;
    constexpr int inputs = 600;
    std::vector<std::vector<uint8_t>> frames;
    while (frames.size() < inputs && std::getline(source, line)) {
        if (line.rfind("FRAME", 0) != 0)
            return 4;
        frames.emplace_back(bytes);
        if (!source.read(reinterpret_cast<char*>(frames.back().data()),
                         bytes)) {
            frames.pop_back();
            break;
        }
    }
    if (frames.empty())
        return 6;
    SvtComponentType* encoder = nullptr;
    SvtAv2EncConfiguration config;
    if (svt_av2_enc_init_handle(&encoder, &config) != SVT_ErrorNone)
        return 7;
    config.enc_mode = 12;
    config.level_of_parallelism = 3;
    config.tile_columns = 1;
    config.tile_rows = 1;
    config.source_width = w;
    config.source_height = h;
    config.frame_rate_numerator = 30;
    config.frame_rate_denominator = 1;
    config.encoder_bit_depth = 8;
    config.pred_structure = LOW_DELAY;
    config.rate_control_mode = SVT_AV2_RC_MODE_CBR;
    config.target_bit_rate = 1000000;
    config.intra_period_length = -1;
    config.rtc = true;
    config.hierarchical_levels = 0;
    std::fprintf(
        stderr,
        "library=%s max_qp=%d min_qp=%d intra_pct=%u buffer=%lld/%lld/%lld\n",
        svt_av2_get_version(),
        config.max_qp_allowed,
        config.min_qp_allowed,
        config.max_intra_bitrate_pct,
        (long long)config.starting_buffer_level_ms,
        (long long)config.optimal_buffer_level_ms,
        (long long)config.maximum_buffer_size_ms);
    if (svt_av2_enc_set_parameter(encoder, &config) != SVT_ErrorNone ||
        svt_av2_enc_init(encoder) != SVT_ErrorNone)
        return 8;
    FILE* csv = std::fopen(argv[2], "w");
    FILE* ivf = std::fopen(argv[3], "wb");
    if (!csv || !ivf)
        return 9;
    const unsigned char header[32] = {
        'D', 'K', 'I', 'F', 0, 0, 32, 0, 'A', 'V', '0', '2', 0, 5, 208, 2,
        30,  0,   0,   0,   1, 0, 0,  0, 88,  2,   0,   0,   0, 0, 0,   0};
    // Kept apart from failed: the encoder is still drained when a file cannot
    // be written
    bool output_ok = std::fwrite(header, 1, 32, ivf) == 32;
    output_ok &=
        std::fprintf(csv, "frame,key,bytes,qp,luma_sse,elapsed_ms\n") > 0;
    std::atomic<int> received{0};
    std::atomic<bool> failed{false};
    auto start = std::chrono::steady_clock::now();
    std::thread reader([&] {
        while (!failed) {
            SvtBufferHeaderType* packet = nullptr;
            auto e = svt_av2_enc_get_packet(encoder, &packet, 0);
            if (e == SVT_NoErrorEmptyQueue) {
                std::this_thread::sleep_for(std::chrono::microseconds(500));
                continue;
            }
            if (e != SVT_ErrorNone || !packet) {
                failed = true;
                break;
            }
            bool end = (packet->flags & SVT_BUFFERFLAG_EOS) != 0;
            if (packet->n_filled_len) {
                auto ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
                output_ok &=
                    std::fprintf(csv,
                                 "%lld,%d,%u,%d,%llu,%.3f\n",
                                 (long long)packet->pts,
                                 packet->pic_type == SVT_AV2_KEY_PICTURE,
                                 packet->n_filled_len,
                                 packet->qp,
                                 (unsigned long long)packet->luma_sse,
                                 ms) > 0;
                output_ok &= std::fflush(csv) == 0;
                uint32_t size = packet->n_filled_len;
                uint64_t pts = packet->pts;
                output_ok &= std::fwrite(&size, 4, 1, ivf) == 1;
                output_ok &= std::fwrite(&pts, 8, 1, ivf) == 1;
                output_ok &=
                    std::fwrite(packet->p_buffer, 1, size, ivf) == size;
                ++received;
            }
            svt_av2_enc_release_out_buffer(&packet);
            if (end)
                break;
        }
    });
    for (int i = 0; i < inputs && !failed; i++) {
        while (i - received >= 3 && !failed)
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        auto f = frames[i % frames.size()];
        if (std::getenv("PROBE_BLACK_START") && i < 30) {
            std::fill(f.begin(), f.begin() + w * h, 16);
            std::fill(f.begin() + w * h, f.end(), 128);
        }
        SvtIOFormat picture = {};
        picture.luma = f.data();
        picture.cb = f.data() + w * h;
        picture.cr = f.data() + w * h * 5 / 4;
        picture.y_stride = w;
        picture.cb_stride = picture.cr_stride = w / 2;
        SvtAv2ComputeQualityInfo quality = {true, false};
        SvtPrivDataNode node = {
            COMPUTE_QUALITY_EVENT, &quality, sizeof(quality), nullptr};
        SvtBufferHeaderType input = {};
        input.size = sizeof(input);
        input.p_buffer = reinterpret_cast<uint8_t*>(&picture);
        input.n_filled_len = bytes;
        input.pts = i;
        input.pic_type =
            i % 15 == 0 ? SVT_AV2_KEY_PICTURE : SVT_AV2_INVALID_PICTURE;
        input.p_app_private = &node;
        const unsigned rates[] = {
            1000000, 2500000, 500000, 1000000, 2500000, 300000, 1000000};
        const unsigned target = rates[std::min(i / 90, 6)];
        SvtAv2RateInfo rate = {};
        rate.target_bit_rate = target;
        SvtPrivDataNode rate_node = {
            RATE_CHANGE_EVENT, &rate, sizeof(rate), &node};
        if (i % 90 == 0)
            input.p_app_private = &rate_node;
        if (svt_av2_enc_send_picture(encoder, &input) != SVT_ErrorNone) {
            failed = true;
            break;
        }
    }
    SvtBufferHeaderType end = {};
    end.size = sizeof(end);
    end.flags = SVT_BUFFERFLAG_EOS;
    end.pic_type = SVT_AV2_INVALID_PICTURE;
    svt_av2_enc_send_picture(encoder, &end);
    reader.join();
    svt_av2_enc_deinit(encoder);
    svt_av2_enc_deinit_handle(encoder);
    output_ok &= std::fclose(csv) == 0;
    output_ok &= std::fclose(ivf) == 0;
    return failed || !output_ok || received != inputs ? 10 : 0;
}
