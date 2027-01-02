/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "enc_cdef.h"
#include "deblocking_filter.h"
#include <stdint.h>
#include "aom_dsp_rtcd.h"
#include "svt_log.h"
#include "rd_cost.h"
#include "rc_process.h"
#include "avm_compat/avm_scale/yv12config.h"
#include "avm_compat/av2/encoder/pickcdef.h"
#include "av1_common.h"
#include "avm_compat/av2/encoder/rd.h"

// Per-plane 16-bit shadow dimensions (mi-aligned stride + height) for the given plane.
static void cdef_plane_dims(AV2_COMMON* cm, int pli, int mi_cols, int mi_rows, int* stride, int* height) {
    const int is_uv       = pli > 0;
    const int ss_x        = is_uv ? cm->seq_params.subsampling_x : 0;
    const int ss_y        = is_uv ? cm->seq_params.subsampling_y : 0;
    const int luma_stride = ((mi_cols << MI_SIZE_LOG2) + 15) & ~15;
    *stride               = luma_stride >> ss_x;
    *height               = (mi_rows << MI_SIZE_LOG2) >> ss_y;
}

// Wrap existing 16-bit plane buffers in a highbd YV12.
static void cdef_wrap_yv12(YV12_BUFFER_CONFIG* y, AV2_COMMON* cm, uint16_t* const buffers[3], int num_planes,
                           int mi_cols, int mi_rows) {
    memset(y, 0, sizeof(*y));
    y->subsampling_x = cm->seq_params.subsampling_x;
    y->subsampling_y = cm->seq_params.subsampling_y;
    y->bit_depth     = cm->seq_params.bit_depth;
    for (int pli = 0; pli < num_planes; pli++) {
        const int is_uv = pli > 0;
        int       stride, height;
        cdef_plane_dims(cm, pli, mi_cols, mi_rows, &stride, &height);
        const int width        = (mi_cols << MI_SIZE_LOG2) >> (is_uv ? cm->seq_params.subsampling_x : 0);
        y->strides[is_uv]      = stride;
        y->widths[is_uv]       = width;
        y->heights[is_uv]      = height;
        y->crop_widths[is_uv]  = width;
        y->crop_heights[is_uv] = height;
        y->buffers[pli]        = buffers[pli];
    }
}

// Load one recon/source plane into a 16-bit shadow plane (mi-aligned stride).
static void cdef_load_plane(uint16_t* dst, int stride, int height, PictureBufferDesc* pic, int pli, bool is_16bit) {
    const int src_stride = pic->stride[pli];
    const int load_w     = AOMMIN(stride, src_stride);
    // Columns the load does not cover (none when the picture stride is the wider one) stay zero
    for (int r = 0; load_w < stride && r < height; r++) {
        memset(&dst[(size_t)r * stride + load_w], 0, sizeof(uint16_t) * (stride - load_w));
    }
    if (is_16bit) {
        const uint16_t* s = (const uint16_t*)pic->buffer[pli];
        for (int r = 0; r < height; r++) {
            svt_memcpy(&dst[(size_t)r * stride], &s[(size_t)r * src_stride], sizeof(uint16_t) * load_w);
        }
    } else {
        svt_convert_8bit_to_16bit(pic->buffer[pli], src_stride, dst, stride, load_w, height);
    }
}

// Directions of the blocks: from the search, that can start before the picture is coded, to the end of the stage
static void cdef_alloc_maps(AV2_COMMON* cm) {
    if (cm->cdef_info.dir_map) {
        return;
    }
    // The 8x8 blocks of whole 64x64 blocks
    CdefInfo* const cdef_info = &cm->cdef_info;
    cdef_info->dir_map_stride = ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols, 4) >> 1;
    const size_t map_size     = (size_t)cdef_info->dir_map_stride * (ALIGN_POWER_OF_TWO(cm->mi_params.mi_rows, 4) >> 1);
    SVT_MALLOC_NO_CHECK(cdef_info->dir_map, map_size);
    SVT_MALLOC_NO_CHECK(cdef_info->var_map, map_size * sizeof(*cdef_info->var_map));
    if (cdef_info->dir_map && cdef_info->var_map) {
        memset(cdef_info->dir_map, CDEF_DIR_UNKNOWN, map_size);
    } else {
        SVT_FREE(cdef_info->dir_map);
        SVT_FREE(cdef_info->var_map);
    }
}

void svt_aom_cdef_build_shadows(SequenceControlSet* scs, PictureControlSet* pcs) {
    PictureParentControlSet* ppcs     = pcs->ppcs;
    AV2_COMMON*              av2cm    = ppcs->av2_cm;
    bool                     is_16bit = scs->static_config.encoder_bit_depth > SVT_EIGHT_BIT;

    PictureBufferDesc* recon_pic;
    svt_aom_get_recon_pic(pcs, &recon_pic, is_16bit);
    PictureBufferDesc* input_pic = is_16bit ? pcs->input_frame16bit : ppcs->enhanced_pic;

    const int num_planes = av1_num_planes(&scs->seq_header.color_config);
    const int mi_cols    = av2cm->mi_params.mi_cols;
    const int mi_rows    = av2cm->mi_params.mi_rows;
    for (int pli = 0; pli < num_planes; pli++) {
        int stride, height;
        cdef_plane_dims(av2cm, pli, mi_cols, mi_rows, &stride, &height);
        const size_t sz = sizeof(uint16_t) * (size_t)stride * height;
        SVT_MALLOC_NO_CHECK(pcs->cdef_shadow_recon[pli], sz);
        cdef_load_plane(pcs->cdef_shadow_recon[pli], stride, height, recon_pic, pli, is_16bit);
        // Only CCSO reads the source copy, in 16-bit encodes
        if (is_16bit && ppcs->ccso_ctrls.enabled) {
            SVT_MALLOC_NO_CHECK(pcs->cdef_shadow_src[pli], sz);
            cdef_load_plane(pcs->cdef_shadow_src[pli], stride, height, input_pic, pli, is_16bit);
        }
    }
    cdef_alloc_maps(av2cm);
}

void svt_aom_cdef_free_shadows(PictureControlSet* pcs) {
    for (int pli = 0; pli < 3; pli++) {
        SVT_FREE(pcs->cdef_shadow_recon[pli]);
        SVT_FREE(pcs->cdef_shadow_src[pli]);
        SVT_FREE(pcs->cdef_border_lines[pli]);
    }
    SVT_FREE(pcs->ppcs->av2_cm->cdef_info.dir_map);
    SVT_FREE(pcs->ppcs->av2_cm->cdef_info.var_map);
}

// Per-thread block context (xd)
void* svt_aom_cdef_xd_alloc(void) {
    MACROBLOCKD* xd = NULL;
    SVT_CALLOC_NO_CHECK(xd, 1, sizeof(*xd));
    return xd;
}

void svt_aom_cdef_xd_free(void* xd) {
    MACROBLOCKD* p = (MACROBLOCKD*)xd;
    SVT_FREE(p);
}

// Reset the reused block context to the fresh-calloc state and set per-plane subsampling.
static void cdef_reset_xd(MACROBLOCKD* xd, AV2_COMMON* cm, int num_planes) {
    memset(xd, 0, sizeof(*xd));
    for (int pli = 0; pli < num_planes; pli++) {
        xd->plane[pli].subsampling_x = pli ? cm->seq_params.subsampling_x : 0;
        xd->plane[pli].subsampling_y = pli ? cm->seq_params.subsampling_y : 0;
    }
}

/*
Apply CDEF to the reconstructed frame using the per-block strengths chosen during
the CDEF search. The filter works on 16-bit samples and needs its own scratch
buffers + a block context, so this:
  1. builds a 16-bit shadow of the recon and loads the recon into it;
  2. allocates the CDEF scratch buffers + a throwaway block context, then filters
     the shadow in place (dst planes are set from the shadow via av2_setup_dst_planes);
  3. writes the filtered shadow back to the recon and frees everything.
*/
void svt_av2_cdef_frame(SequenceControlSet* scs, PictureControlSet* pcs, void* xd_ptr) {
    PictureParentControlSet* ppcs      = pcs->ppcs;
    AV2_COMMON*              av2cm     = ppcs->av2_cm;
    CdefInfo* const          cdef_info = &av2cm->cdef_info;
    bool                     is_16bit  = scs->static_config.encoder_bit_depth > SVT_EIGHT_BIT;

    PictureBufferDesc* recon_pic;
    svt_aom_get_recon_pic(pcs, &recon_pic, is_16bit);

    const int num_planes  = av1_num_planes(&scs->seq_header.color_config);
    const int mi_cols     = av2cm->mi_params.mi_cols;
    const int mi_rows     = av2cm->mi_params.mi_rows;
    const int luma_stride = ALIGN_POWER_OF_TWO(mi_cols << MI_SIZE_LOG2, 4);
    const int num_bufs    = 3;

    // 1. Wrap the shared per-picture 16-bit recon shadow (filtered in place).
    YV12_BUFFER_CONFIG recon16;
    cdef_wrap_yv12(&recon16, av2cm, pcs->cdef_shadow_recon, num_planes, mi_cols, mi_rows);

    // 2. Allocate the CDEF apply scratch buffers, set up the block context, then apply in place.
    SVT_MALLOC_NO_CHECK(cdef_info->srcbuf, sizeof(*cdef_info->srcbuf) * CDEF_INBUF_SIZE);
    for (int plane = 0; plane < num_planes; plane++) {
        const int shift = plane == AVM_PLANE_Y ? 0 : av2cm->seq_params.subsampling_x;
        SVT_MALLOC_NO_CHECK(
            cdef_info->linebuf[plane],
            sizeof(*cdef_info->linebuf[plane]) * num_bufs * (CDEF_VBORDER << 1) * (luma_stride >> shift));
        const int block_height = (CDEF_BLOCKSIZE << (MI_SIZE_LOG2 - shift)) * 2 * CDEF_VBORDER;
        SVT_MALLOC_NO_CHECK(cdef_info->colbuf[plane], sizeof(*cdef_info->colbuf[plane]) * block_height * CDEF_HBORDER);
    }

    MACROBLOCKD* xd = (MACROBLOCKD*)xd_ptr;
    cdef_reset_xd(xd, av2cm, num_planes);

    av2_cdef_frame(&recon16, av2cm, xd, av2_cdef_init_fb_row);

    SVT_FREE(cdef_info->srcbuf);
    for (int plane = 0; plane < num_planes; plane++) {
        SVT_FREE(cdef_info->linebuf[plane]);
        SVT_FREE(cdef_info->colbuf[plane]);
    }

    // 3. Write the filtered shadow back to the recon.
    for (int pli = 0; pli < num_planes; pli++) {
        const int is_uv      = pli > 0;
        const int stride     = recon16.strides[is_uv];
        const int height     = recon16.heights[is_uv];
        const int rec_stride = recon_pic->stride[pli];
        const int store_w    = AOMMIN(stride, rec_stride);
        uint16_t* src16      = recon16.buffers[pli];
        if (is_16bit) {
            uint16_t* rec = (uint16_t*)recon_pic->buffer[pli];
            for (int r = 0; r < height; r++) {
                svt_memcpy(&rec[(size_t)r * rec_stride], &src16[(size_t)r * stride], sizeof(uint16_t) * store_w);
            }
        } else {
            svt_convert_16bit_to_8bit(src16, stride, recon_pic->buffer[pli], rec_stride, store_w, height);
        }
    }
}

// Search the blocks in a range of columns and rows. early_dlf: in the buffers of the early deblocking, not in the recon
static void cdef_search_blocks(PictureControlSet* pcs, bool early_dlf, const uint8_t* searched, int fbc_start,
                               int fbc_end, int fbr_start, int fbr_end) {
    PictureParentControlSet* ppcs     = pcs->ppcs;
    AV2_COMMON*              cm       = ppcs->av2_cm;
    const bool               is_16bit = pcs->scs->static_config.encoder_bit_depth > SVT_EIGHT_BIT;
    PictureBufferDesc*       recon_pic;
    svt_aom_get_recon_pic(pcs, &recon_pic, is_16bit);
    const PictureBufferDesc* input_pic = is_16bit ? pcs->input_frame16bit : ppcs->enhanced_pic;

    CdefSearchPlanes planes = {.rec_16bit = early_dlf || is_16bit, .src_16bit = is_16bit};
    for (int pli = 0; pli < av2_num_planes(cm); pli++) {
        planes.rec[pli]        = recon_pic->buffer[pli];
        planes.rec_stride[pli] = recon_pic->stride[pli];
        planes.src[pli]        = input_pic->buffer[pli];
        planes.src_stride[pli] = input_pic->stride[pli];
        if (early_dlf) {
            planes.rec[pli] = svt_av2_dlf_early_plane(pcs, pli, &planes.rec_stride[pli]);
        }
    }
    CdefSearchContext ctx;
    ctx.mse[0]       = pcs->mse_seg[0];
    ctx.mse[1]       = pcs->mse_seg[1];
    ctx.skip         = pcs->skip_cdef_seg;
    ctx.cand_mask[0] = ppcs->cdef_search_ctrls.cand_mask[0];
    ctx.cand_mask[1] = ppcs->cdef_search_ctrls.cand_mask[1];
    av2_cdef_search(&planes,
                    cm,
                    (CDEF_PICK_METHOD)ppcs->cdef_search_ctrls.cdef_pick_method,
                    searched,
                    &ctx,
                    fbc_start,
                    fbc_end,
                    fbr_start,
                    fbr_end);
}

/*
Search one segment for the best CDEF strengths: for each 64x64 filter block in this
segment's range, measure the per-strength distortion of the recon against the source
and store it in the shared per-block arrays for the joint decision done in the finish.
The blocks that were searched early are done.
*/
void svt_av2_cdef_search(PictureControlSet* pcs, uint32_t segment_index) {
    const PictureParentControlSet* ppcs = pcs->ppcs;
    uint32_t                       x_seg, y_seg;
    const uint32_t                 b64_w = (ppcs->aligned_width + 64 - 1) / 64;
    const uint32_t                 b64_h = (ppcs->aligned_height + 64 - 1) / 64;
    SEGMENT_CONVERT_IDX_TO_XY(segment_index, x_seg, y_seg, pcs->cdef_segments_column_count);
    cdef_search_blocks(pcs,
                       false,
                       pcs->cdef_searched,
                       SEGMENT_START_IDX(x_seg, b64_w, pcs->cdef_segments_column_count),
                       SEGMENT_END_IDX(x_seg, b64_w, pcs->cdef_segments_column_count),
                       SEGMENT_START_IDX(y_seg, b64_h, pcs->cdef_segments_row_count),
                       SEGMENT_END_IDX(y_seg, b64_h, pcs->cdef_segments_row_count));
}

int svt_av2_cdef_early_mode = 0;

void svt_av2_cdef_early_reset(PictureControlSet* pcs) {
    const uint32_t cols   = (pcs->ppcs->aligned_width + 63) / 64;
    const uint32_t rows   = (pcs->ppcs->aligned_height + 63) / 64;
    pcs->cdef_ready_count = pcs->cdef_ready_next = 0;
    memset(pcs->cdef_searched, 0, cols * rows);
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            pcs->cdef_waits_for[r * cols + c] = (uint8_t)((1 + (r > 0) + (r + 1 < rows)) *
                                                          (1 + (c > 0) + (c + 1 < cols)));
        }
    }
}

bool svt_av2_cdef_early_allowed(const PictureControlSet* pcs) {
    const SequenceControlSet* scs  = pcs->scs;
    const AV2_COMMON*         cm   = pcs->ppcs->av2_cm;
    const CdefSearchControls* ctrl = &pcs->ppcs->cdef_search_ctrls;
    // A recode would code the picture again
    return svt_av2_cdef_early_mode != 1 && scs->static_config.rtc && pcs->enc_mode >= ENC_M12 && scs->lp > 1 &&
        scs->seq_header.cdef_level && pcs->ppcs->cdef_level && !ctrl->use_reference_cdef_fs && !ctrl->use_qp_strength &&
        cm->mib_size == MI_SIZE_64X64 && !cm->bridge_frame_info.is_bridge_frame &&
        scs->static_config.max_bit_rate == 0 && scs->static_config.rate_control_mode != SVT_AV2_RC_MODE_VBR;
}

// The search of a block reads 2 lines and 8 columns of its neighbours: it can start when the 9 blocks are coded
void svt_av2_cdef_block_coded(PictureControlSet* pcs, uint32_t col, uint32_t row) {
    const uint32_t cols = (pcs->ppcs->aligned_width + 63) / 64;
    const uint32_t rows = (pcs->ppcs->aligned_height + 63) / 64;
    for (uint32_t r = row > 0 ? row - 1 : 0; r <= AOMMIN(row + 1, rows - 1); r++) {
        for (uint32_t c = col > 0 ? col - 1 : 0; c <= AOMMIN(col + 1, cols - 1); c++) {
            if (--pcs->cdef_waits_for[r * cols + c] == 0) {
                pcs->cdef_ready[pcs->cdef_ready_count++] = (uint16_t)(r * cols + c);
            }
        }
    }
}

// All blocks of the row above are ready now, and those of the last row
void svt_av2_cdef_row_deblocked(PictureControlSet* pcs, uint32_t row) {
    const uint32_t cols = (pcs->ppcs->aligned_width + 63) / 64;
    const uint32_t rows = (pcs->ppcs->aligned_height + 63) / 64;
    const uint32_t end  = (row + 1 == rows ? rows : row) * cols;
    while (pcs->cdef_ready_count < end) {
        pcs->cdef_ready[pcs->cdef_ready_count] = (uint16_t)pcs->cdef_ready_count;
        pcs->cdef_ready_count++;
    }
}

int svt_av2_cdef_take_block(PictureControlSet* pcs) {
    AV2_COMMON* cm = pcs->ppcs->av2_cm;
    if (pcs->cdef_ready_next == pcs->cdef_ready_count) {
        return -1;
    }
    cdef_alloc_maps(cm);
    return cm->cdef_info.dir_map ? pcs->cdef_ready[pcs->cdef_ready_next++] : -1;
}

void svt_av2_cdef_search_early(PictureControlSet* pcs, int block) {
    const int cols = (pcs->ppcs->aligned_width + 63) / 64;
    const int row  = block / cols;
    const int col  = block % cols;
    // With deblocking the samples come from its buffers: the last lines are not in the recon yet
    cdef_search_blocks(pcs, pcs->ppcs->dlf_ctrls.enabled, NULL, col, col + 1, row, row + 1);
    pcs->cdef_searched[block] = 1;
}

/*
Finalize CDEF for the frame (runs once, after every segment has been searched): from
the collected per-block distortion, run the joint strength RD search and write the
chosen strengths per superblock — or take a frame-level shortcut when enabled.
*/
void svt_av2_cdef_finish(PictureControlSet* pcs) {
    PictureParentControlSet* ppcs              = pcs->ppcs;
    AV2_COMMON*              av2cm             = ppcs->av2_cm;
    FrameHeader*             frm_hdr           = &ppcs->frm_hdr;
    CdefSearchControls*      cdef_search_ctrls = &ppcs->cdef_search_ctrls;

    CdefSearchContext ctx;
    ctx.mse[0]            = pcs->mse_seg[0];
    ctx.mse[1]            = pcs->mse_seg[1];
    ctx.skip              = pcs->skip_cdef_seg;
    ctx.cand_mask[0]      = 0;
    ctx.cand_mask[1]      = 0;
    const int full_lambda = av2_compute_rd_mult(av2cm, frm_hdr->quantization_params.base_q_idx);

    // 1a. QP shortcut: derive the strengths from the frame QP, no per-block search.
    if (cdef_search_ctrls->use_qp_strength) {
        av2_cdef_finish(av2cm, CDEF_PICK_FROM_Q, full_lambda, &ctx);
        return;
    }
    // 1b. Reference-strength shortcut: reuse a reference frame's chosen strengths.
    if (cdef_search_ctrls->use_reference_cdef_fs) {
        const int32_t nvfb       = (av2cm->mi_params.mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
        const int32_t nhfb       = (av2cm->mi_params.mi_cols + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
        const int32_t av2_stride = av2cm->mi_params.mi_stride;
        for (int32_t r = 0; r < nvfb; ++r) {
            for (int32_t c = 0; c < nhfb; ++c) {
                MB_MODE_INFO* am = av2cm->mi_params.mi_grid_base[(MI_SIZE_64X64 * r) * av2_stride + MI_SIZE_64X64 * c];
                if (am) {
                    am->cdef_strength = 0;
                }
            }
        }
        av2cm->cdef_info.nb_cdef_strengths    = 1;
        av2cm->cdef_info.cdef_damping         = 3 + (frm_hdr->quantization_params.base_q_idx >> 6);
        av2cm->cdef_info.cdef_strengths[0]    = cdef_search_ctrls->pred_y_f;
        av2cm->cdef_info.cdef_uv_strengths[0] = cdef_search_ctrls->pred_uv_f;
        av2cm->cdef_info.cdef_frame_enable    = (cdef_search_ctrls->pred_y_f || cdef_search_ctrls->pred_uv_f) ? 1 : 0;
        return;
    }

    // 2. Full joint strength search over the collected per-block distortion.
    av2_cdef_finish(av2cm, (CDEF_PICK_METHOD)cdef_search_ctrls->cdef_pick_method, full_lambda, &ctx);
}

// Lines kept at each border between two filter block rows: CDEF_VBORDER above it and CDEF_VBORDER below it
#define CDEF_BORDER_LINES (2 * CDEF_VBORDER)

static int cdef_fb_rows(const AV2_COMMON* cm) {
    return (cm->mi_params.mi_rows + MI_SIZE_64X64 - 1) / MI_SIZE_64X64;
}

int svt_av2_cdef_apply_mode = 0;

// One thread for each 640x360 samples: the rows of a smaller picture are too few to wake up other threads
#define CDEF_APPLY_SAMPLES (640 * 360)

uint32_t svt_av2_cdef_apply_threads(const PictureControlSet* pcs) {
    const SequenceControlSet* scs = pcs->scs;
    if (!scs->static_config.rtc || scs->lp == 1) {
        return 1; // several pictures are coded at the same time, or there is one thread
    }
    const uint32_t samples = (uint32_t)pcs->ppcs->aligned_width * pcs->ppcs->aligned_height;
    const uint32_t wanted  = svt_av2_cdef_apply_mode ? (uint32_t)svt_av2_cdef_apply_mode : samples / CDEF_APPLY_SAMPLES;
    return AOMMIN(AOMMAX(wanted, 1), AOMMIN(scs->cdef_process_init_count, (uint32_t)cdef_fb_rows(pcs->ppcs->av2_cm)));
}

bool svt_av2_cdef_rows_init(SequenceControlSet* scs, PictureControlSet* pcs) {
    AV2_COMMON* cm         = pcs->ppcs->av2_cm;
    const int   num_planes = av1_num_planes(&scs->seq_header.color_config);
    const int   rows       = cdef_fb_rows(cm);
    for (int pli = 0; pli < num_planes; pli++) {
        int stride, height;
        cdef_plane_dims(cm, pli, cm->mi_params.mi_cols, cm->mi_params.mi_rows, &stride, &height);
        const int row_height = 64 >> (pli ? cm->seq_params.subsampling_y : 0);
        SVT_MALLOC_NO_CHECK(pcs->cdef_border_lines[pli],
                            sizeof(uint16_t) * (size_t)stride * CDEF_BORDER_LINES * AOMMAX(rows - 1, 1));
        if (!pcs->cdef_border_lines[pli]) {
            return false;
        }
        for (int r = 0; r < rows - 1; r++) {
            svt_memcpy(&pcs->cdef_border_lines[pli][(size_t)r * CDEF_BORDER_LINES * stride],
                       &pcs->cdef_shadow_recon[pli][(size_t)((r + 1) * row_height - CDEF_VBORDER) * stride],
                       sizeof(uint16_t) * stride * CDEF_BORDER_LINES);
        }
    }
    pcs->cdef_next_row  = 1; // the caller filters row 0
    pcs->cdef_rows      = rows;
    pcs->cdef_rows_left = rows;
    return true;
}

// Row setup for av2_cdef_fb_row(): as av2_cdef_init_fb_row(), with the lines saved before any row was filtered
static void cdef_init_saved_row(AV2_COMMON* const cm, MACROBLOCKD* const xd, CdefBlockInfo* const fb_info,
                                uint16_t** const linebuf, uint16_t* const src, struct AV2CdefSyncData* const cdef_sync,
                                int fbr) {
    (void)cdef_sync;
    const int num_planes = av2_num_planes(cm);
    const int rows       = cdef_fb_rows(cm);

    fb_info->frame_boundary[TOP]    = fbr == 0;
    fb_info->frame_boundary[BOTTOM] = fbr == rows - 1 || MI_SIZE_64X64 * (fbr + 1) == cm->mi_params.mi_rows;
    fb_info->src                    = src;
    fb_info->damping                = cm->cdef_info.cdef_damping;
    fb_info->coeff_shift            = AVMMAX(cm->seq_params.bit_depth - 8, 0);
    av2_zero(fb_info->dir);
    av2_zero(fb_info->var);
    for (int plane = 0; plane < num_planes; plane++) {
        const size_t stride = ALIGN_POWER_OF_TWO(cm->mi_params.mi_cols << MI_SIZE_LOG2, 4) >>
            xd->plane[plane].subsampling_x;
        // The first row has no lines above and the last row none below: they are not read
        fb_info->top_linebuf[plane] = &linebuf[plane][stride * CDEF_BORDER_LINES * AVMMAX(fbr - 1, 0)];
        fb_info->bot_linebuf[plane] =
            &linebuf[plane][stride * (CDEF_BORDER_LINES * AVMMIN(fbr, AVMMAX(rows - 2, 0)) + CDEF_VBORDER)];
    }
}

bool svt_av2_cdef_rows(PictureControlSet* pcs, void* xd_ptr, bool first_row) {
    AV2_COMMON*        cm         = NULL;
    MACROBLOCKD*       xd         = (MACROBLOCKD*)xd_ptr;
    PictureBufferDesc* recon_pic  = NULL;
    bool               is_16bit   = false;
    int                num_planes = 0;
    int                rows_done  = 0;
    YV12_BUFFER_CONFIG recon16;
    uint16_t*          colbuf[MAX_MB_PLANE] = {NULL};
    bool               last                 = false;
    // As large as the scratch buffers of svt_av2_cdef_frame()
    DECLARE_ALIGNED(32, uint16_t, srcbuf[CDEF_INBUF_SIZE]);
    DECLARE_ALIGNED(
        32, uint16_t, colbufs[MAX_MB_PLANE][(CDEF_BLOCKSIZE << MI_SIZE_LOG2) * 2 * CDEF_VBORDER * CDEF_HBORDER]);
    for (;;) {
        int fbr = 0;
        if (!first_row) {
            svt_block_on_mutex(pcs->cdef_search_mutex);
            pcs->cdef_rows_left -= rows_done;
            last = rows_done && pcs->cdef_rows_left == 0;
            fbr  = pcs->cdef_next_row < pcs->cdef_rows ? pcs->cdef_next_row++ : -1;
            svt_release_mutex(pcs->cdef_search_mutex);
        }
        first_row = false;
        if (fbr < 0) {
            return last;
        }
        if (!rows_done) {
            // The first row
            SequenceControlSet* scs = pcs->scs;
            cm                      = pcs->ppcs->av2_cm;
            is_16bit                = scs->static_config.encoder_bit_depth > SVT_EIGHT_BIT;
            num_planes              = av1_num_planes(&scs->seq_header.color_config);
            rows_done               = 1;
            svt_aom_get_recon_pic(pcs, &recon_pic, is_16bit);
            cdef_wrap_yv12(
                &recon16, cm, pcs->cdef_shadow_recon, num_planes, cm->mi_params.mi_cols, cm->mi_params.mi_rows);
            for (int plane = 0; plane < num_planes; plane++) {
                colbuf[plane] = colbufs[plane];
            }
            cdef_reset_xd(xd, cm, num_planes);
            av2_setup_dst_planes(xd->plane, &recon16, 0, 0, 0, num_planes, NULL);
        }
        av2_cdef_fb_row(cm, xd, pcs->cdef_border_lines, colbuf, srcbuf, fbr, cdef_init_saved_row, NULL);

        // Write the filtered row back to the recon
        for (int pli = 0; pli < num_planes; pli++) {
            const int is_uv      = pli > 0;
            const int stride     = recon16.strides[is_uv];
            const int row_height = 64 >> (pli ? cm->seq_params.subsampling_y : 0);
            const int y          = fbr * row_height;
            const int height     = AOMMIN(row_height, recon16.heights[is_uv] - y);
            const int rec_stride = recon_pic->stride[pli];
            const int store_w    = AOMMIN(stride, rec_stride);
            uint16_t* src16      = &recon16.buffers[pli][(size_t)y * stride];
            if (is_16bit) {
                uint16_t* rec = (uint16_t*)recon_pic->buffer[pli] + (size_t)y * rec_stride;
                for (int r = 0; r < height; r++) {
                    svt_memcpy(&rec[(size_t)r * rec_stride], &src16[(size_t)r * stride], sizeof(uint16_t) * store_w);
                }
            } else {
                svt_convert_16bit_to_8bit(
                    src16, stride, recon_pic->buffer[pli] + (size_t)y * rec_stride, rec_stride, store_w, height);
            }
        }
    }
}
