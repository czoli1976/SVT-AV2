/*
* Copyright(c) 2019 Intel Corporation
* Copyright (c) 2016, Alliance for Open Media. All rights reserved
*
* This source code is subject to the terms of the BSD 2 Clause License and
* the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
* was not distributed with this source code in the LICENSE file, you can
* obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
* Media Patent License 1.0 was not distributed with this source code in the
* PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
*/

#include <string.h>

#include "deblocking_filter.h"
#include "definitions.h"
#include "utility.h"
#include "pcs.h"
#include "coding_unit.h"
#include "sequence_control_set.h"
#include "reference_object.h"
#include "inv_transforms.h"
#include "aom_dsp_rtcd.h"
#include "enc_inter_prediction.h"
#include "av1_common.h"
#include "avm_compat/avm_scale/yv12config.h"
#include "avm_compat/av2/common/av2_loopfilter.h"
#include "avm_compat/av2/encoder/picklpf.h"
#include "avm_compat/av2/encoder/rd.h"

// Padding so boundary-edge filter writes stay within the shadow buffers.
#define DLF_SHADOW_PAD (MAX_MIB_SIZE * MI_SIZE)

// Per-plane 16-bit shadow dimensions (mi-aligned stride + right padding, height) for the given plane.
static void dlf_plane_dims(AV2_COMMON* cm, int pli, int mi_cols, int mi_rows, int* stride, int* height) {
    const int is_uv       = pli > 0;
    const int ss_x        = is_uv ? cm->seq_params.subsampling_x : 0;
    const int ss_y        = is_uv ? cm->seq_params.subsampling_y : 0;
    const int luma_stride = ((mi_cols << MI_SIZE_LOG2) + 15) & ~15;
    *stride               = (luma_stride >> ss_x) + DLF_SHADOW_PAD;
    *height               = (mi_rows << MI_SIZE_LOG2) >> ss_y;
}

// Wrap existing 16-bit plane buffers in a highbd YV12.
static void dlf_wrap_yv12(YV12_BUFFER_CONFIG* y, AV2_COMMON* cm, uint16_t* const buffers[3], int num_planes,
                          int mi_cols, int mi_rows) {
    memset(y, 0, sizeof(*y));
    y->subsampling_x = cm->seq_params.subsampling_x;
    y->subsampling_y = cm->seq_params.subsampling_y;
    y->bit_depth     = cm->seq_params.bit_depth;
    for (int pli = 0; pli < num_planes; pli++) {
        const int is_uv = pli > 0;
        int       stride, height;
        dlf_plane_dims(cm, pli, mi_cols, mi_rows, &stride, &height);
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
static void dlf_load_plane(uint16_t* dst, int stride, int start, int height, PictureBufferDesc* pic, int pli,
                           bool is_16bit) {
    const int src_stride = pic->stride[pli];
    if (start >= height) {
        return; // all lines were loaded early
    }
    const int load_w     = AOMMIN(stride, src_stride);
    if (is_16bit) {
        const uint16_t* s = (const uint16_t*)pic->buffer[pli];
        for (int r = start; r < height; r++) {
            svt_memcpy(&dst[(size_t)r * stride], &s[(size_t)r * src_stride], sizeof(uint16_t) * load_w);
        }
    } else {
        svt_convert_8bit_to_16bit(pic->buffer[pli] + (size_t)start * src_stride,
                                  src_stride,
                                  dst + (size_t)start * stride,
                                  stride,
                                  load_w,
                                  height - start);
    }
}

// Write lines of the filtered plane back to the recon (16->8 uses the SIMD-dispatched kernel).
static void dlf_store_plane(const YV12_BUFFER_CONFIG* recon16, int start, int end, PictureBufferDesc* pic, int pli,
                            bool is_16bit) {
    const int stride     = recon16->strides[pli > 0];
    const int rec_stride = pic->stride[pli];
    const int store_w    = AOMMIN(stride, rec_stride);
    uint16_t* src        = recon16->buffers[pli] + (size_t)start * stride;
    if (end <= start) {
        return;
    }
    if (is_16bit) {
        uint16_t* d = (uint16_t*)pic->buffer[pli] + (size_t)start * rec_stride;
        for (int r = 0; r < end - start; r++) {
            svt_memcpy(&d[(size_t)r * rec_stride], &src[(size_t)r * stride], sizeof(uint16_t) * store_w);
        }
    } else {
        svt_convert_16bit_to_8bit(
            src, stride, pic->buffer[pli] + (size_t)start * rec_stride, rec_stride, store_w, end - start);
    }
}

// First line of a superblock row in a plane
static int dlf_sb_row_line(const AV2_COMMON* cm, int sb_row, int pli) {
    return (sb_row * cm->mib_size << MI_SIZE_LOG2) >> (pli ? cm->seq_params.subsampling_y : 0);
}

// Take the buffers for a picture
static bool dlf_take_buffers(PictureControlSet* pcs) {
    EncodeContext* enc_ctx = pcs->scs->enc_ctx;
    AV2_COMMON*    cm      = pcs->ppcs->av2_cm;
    if (svt_av2_dlf_early_mode == 4) { // test
        return false;
    }
    if (!pcs->dlf_bufs) {
        svt_block_on_mutex(enc_ctx->dlf_bufs_mutex);
        pcs->dlf_bufs = enc_ctx->dlf_bufs;
        if (pcs->dlf_bufs) {
            enc_ctx->dlf_bufs = pcs->dlf_bufs->next;
        }
        svt_release_mutex(enc_ctx->dlf_bufs_mutex);
        if (!pcs->dlf_bufs) {
            SVT_CALLOC_NO_CHECK(pcs->dlf_bufs, 1, sizeof(*pcs->dlf_bufs));
        }
        if (!pcs->dlf_bufs) {
            return false;
        }
        pcs->dlf_bufs->next = NULL;
    }
    DlfBuffers* bufs = pcs->dlf_bufs;
    for (int pli = 0; pli < av2_num_planes(cm); pli++) {
        int stride, height;
        dlf_plane_dims(cm, pli, cm->mi_params.mi_cols, cm->mi_params.mi_rows, &stride, &height);
        const size_t sz = sizeof(uint16_t) * (size_t)stride * (height + DLF_SHADOW_PAD); // bottom padding
        if (bufs->size[pli] < sz) {
            SVT_FREE(bufs->plane[pli]);
            bufs->size[pli] = 0;
            SVT_CALLOC_NO_CHECK(bufs->plane[pli], 1, sz);
            if (!bufs->plane[pli]) {
                return false;
            }
            bufs->size[pli] = sz;
        }
    }
    return true;
}

static void dlf_give_buffers(PictureControlSet* pcs) {
    EncodeContext* enc_ctx = pcs->scs->enc_ctx;
    if (pcs->dlf_bufs) {
        svt_block_on_mutex(enc_ctx->dlf_bufs_mutex);
        pcs->dlf_bufs->next = enc_ctx->dlf_bufs;
        enc_ctx->dlf_bufs   = pcs->dlf_bufs;
        svt_release_mutex(enc_ctx->dlf_bufs_mutex);
        pcs->dlf_bufs = NULL;
    }
}

SvtErrorType svt_aom_dlf_build_shadows(SequenceControlSet* scs, PictureControlSet* pcs) {
    PictureParentControlSet* ppcs     = pcs->ppcs;
    AV2_COMMON*              av2cm    = ppcs->av2_cm;
    bool                     is_16bit = scs->static_config.encoder_bit_depth > SVT_EIGHT_BIT;

    PictureBufferDesc* recon_pic;
    svt_aom_get_recon_pic(pcs, &recon_pic, is_16bit);
    PictureBufferDesc* input_pic = is_16bit ? pcs->input_frame16bit : ppcs->enhanced_pic;

    const int num_planes = av2_num_planes(av2cm);
    const int mi_cols    = av2cm->mi_params.mi_cols;
    const int mi_rows    = av2cm->mi_params.mi_rows;
    if (ppcs->dlf_ctrls.pick_from_q && !dlf_take_buffers(pcs)) {
        return SVT_ErrorInsufficientResources;
    }
    for (int pli = 0; pli < num_planes; pli++) {
        int stride, height;
        dlf_plane_dims(av2cm, pli, mi_cols, mi_rows, &stride, &height);
        const size_t sz = sizeof(uint16_t) * (size_t)stride * (height + DLF_SHADOW_PAD); // bottom padding
        // Only the search needs the other two. The filter does not read the padding, so it can keep old samples.
        if (ppcs->dlf_ctrls.pick_from_q) {
            pcs->dlf_shadow_bak[pli] = pcs->dlf_bufs->plane[pli];
            dlf_load_plane(pcs->dlf_shadow_bak[pli],
                           stride,
                           dlf_sb_row_line(av2cm, pcs->dlf_rows_done, pli),
                           height,
                           recon_pic,
                           pli,
                           is_16bit);
            continue;
        }
        SVT_CALLOC_NO_CHECK(pcs->dlf_shadow_bak[pli], 1, sz);
        dlf_load_plane(pcs->dlf_shadow_bak[pli], stride, 0, height, recon_pic, pli, is_16bit);
        SVT_CALLOC_NO_CHECK(pcs->dlf_shadow_recon[pli], 1, sz);
        SVT_CALLOC_NO_CHECK(pcs->dlf_shadow_src[pli], 1, sz);
        dlf_load_plane(pcs->dlf_shadow_recon[pli], stride, 0, height, recon_pic, pli, is_16bit);
        dlf_load_plane(pcs->dlf_shadow_src[pli], stride, 0, height, input_pic, pli, is_16bit);
    }
    return SVT_ErrorNone;
}

void svt_aom_dlf_free_shadows(PictureControlSet* pcs) {
    for (int pli = 0; pli < 3; pli++) {
        if (pcs->ppcs->dlf_ctrls.pick_from_q) {
            pcs->dlf_shadow_bak[pli] = NULL; // of the buffers
            continue;
        }
        SVT_FREE(pcs->dlf_shadow_recon[pli]);
        SVT_FREE(pcs->dlf_shadow_src[pli]);
        SVT_FREE(pcs->dlf_shadow_bak[pli]);
    }
    dlf_give_buffers(pcs);
}

// Per-thread block context (xd)
struct macroblockd* svt_aom_dlf_xd_alloc(void) {
    MACROBLOCKD* xd = NULL;
    SVT_CALLOC_NO_CHECK(xd, 1, sizeof(*xd));
    return xd;
}

void svt_aom_dlf_xd_free(struct macroblockd* xd) {
    SVT_FREE(xd);
}

// Reset the reused block context to the fresh-calloc state and set per-plane subsampling.
static void dlf_reset_xd(MACROBLOCKD* xd, AV2_COMMON* cm, int num_planes) {
    memset(xd, 0, sizeof(*xd));
    for (int pli = 0; pli < num_planes; pli++) {
        xd->plane[pli].subsampling_x = pli ? cm->seq_params.subsampling_x : 0;
        xd->plane[pli].subsampling_y = pli ? cm->seq_params.subsampling_y : 0;
    }
}

/*
RD-search the frame's deblocking params (delta_q + per-plane on/off) into cm->lf.
Builds 16-bit shadows of the recon (to filter/measure), the source (reference),
and an unfiltered backup, sets up a throwaway block context, and runs the AV2
search — which leaves the recon shadow unfiltered on return. cm->lf is what the
apply and the bitstream both read.
*/
/*
Luma deblocking state used by the MD trial deblock of the partition search (avm
encode_frame_internal: apply_deblocking_filter[0] + av2_loop_filter_frame_init(cm, 0, 1)).
avm keeps the previous frame's deltas here; SVT's pooled av2_cm has no previous-frame state, so
start from the neutral point of the DLF search (apply on, deltas 0). Only called when DLF is
enabled, because svt_av2_dlf_search() then rewrites every field before the apply and the bitstream.
*/
void svt_av2_dlf_init_for_md(PictureControlSet* pcs) {
    AV2_COMMON* const        cm = pcs->ppcs->av2_cm;
    struct loopfilter* const lf = &cm->lf;
    assert(pcs->ppcs->dlf_ctrls.enabled);
    lf->apply_deblocking_filter[VERT_EDGE] = 1;
    lf->apply_deblocking_filter[HORZ_EDGE] = 1;
    lf->delta_q_luma[VERT_EDGE] = lf->delta_q_luma[HORZ_EDGE] = 0;
    lf->delta_side_luma[VERT_EDGE] = lf->delta_side_luma[HORZ_EDGE] = 0;
    av2_loop_filter_frame_init(cm, 0, 1);
}

void svt_av2_dlf_search(PictureControlSet* pcs, struct macroblockd* xd) {
    PictureParentControlSet* ppcs  = pcs->ppcs;
    AV2_COMMON*              av2cm = ppcs->av2_cm;

    const int num_planes = av2_num_planes(av2cm);
    const int mi_cols    = av2cm->mi_params.mi_cols;
    const int mi_rows    = av2cm->mi_params.mi_rows;

    // 1. Wrap the shared per-picture 16-bit shadows: recon (to filter) + source (reference) + backup.
    YV12_BUFFER_CONFIG recon16, ref, bak16;
    dlf_wrap_yv12(&recon16, av2cm, pcs->dlf_shadow_recon, num_planes, mi_cols, mi_rows);
    dlf_wrap_yv12(&ref, av2cm, pcs->dlf_shadow_src, num_planes, mi_cols, mi_rows);
    dlf_wrap_yv12(&bak16, av2cm, pcs->dlf_shadow_bak, num_planes, mi_cols, mi_rows);

    // 2. Reset the thread's block context.
    dlf_reset_xd(xd, av2cm, num_planes);

    // 3. Run the RD search into cm->lf using this frame's RD multiplier.
    const int rdmult = av2_compute_rd_mult(av2cm, ppcs->frm_hdr.quantization_params.base_q_idx);
    av2_pick_filter_level(av2cm,
                          xd,
                          &recon16,
                          &ref,
                          &bak16,
                          rdmult,
                          num_planes,
                          ppcs->dlf_ctrls.early_exit_convergence,
                          ppcs->dlf_ctrls.fast_search,
                          ppcs->dlf_ctrls.pick_from_q);
}

int svt_av2_dlf_sb_units(const PictureControlSet* pcs) {
    const AV2_COMMON* const cm = pcs->ppcs->av2_cm;
    const int               mi = pcs->dlf_horz_pass ? cm->mi_params.mi_cols : cm->mi_params.mi_rows;
    return (mi + cm->mib_size - 1) / cm->mib_size - (pcs->dlf_horz_pass ? 0 : pcs->dlf_rows_done);
}

void svt_av2_dlf_units(PictureControlSet* pcs, struct macroblockd* xd) {
    AV2_COMMON* const  cm         = pcs->ppcs->av2_cm;
    const int          num_planes = av2_num_planes(cm);
    const int          units      = svt_av2_dlf_sb_units(pcs);
    YV12_BUFFER_CONFIG recon16;
    dlf_wrap_yv12(&recon16, cm, pcs->dlf_shadow_bak, num_planes, cm->mi_params.mi_cols, cm->mi_params.mi_rows);
    dlf_reset_xd(xd, cm, num_planes);
    for (;;) {
        svt_block_on_mutex(pcs->cdef_search_mutex);
        const int unit = pcs->dlf_next_unit++;
        svt_release_mutex(pcs->cdef_search_mutex);
        if (unit >= units) {
            return;
        }
        if (pcs->dlf_horz_pass) {
            av2_loop_filter_horz_sb_col(
                &recon16, cm, xd, num_planes, pcs->dlf_rows_done * cm->mib_size, unit * cm->mib_size);
        } else {
            av2_loop_filter_vert_sb_row(&recon16, cm, xd, num_planes, (pcs->dlf_rows_done + unit) * cm->mib_size);
        }
    }
}

int svt_av2_dlf_early_mode = 0;

// One thread for each 640x360 samples: the passes of a smaller picture are too short to wake up other threads
uint32_t svt_av2_dlf_max_threads(const PictureControlSet* pcs) {
    return MAX(1, (uint32_t)pcs->ppcs->aligned_width * pcs->ppcs->aligned_height / (640 * 360));
}

uint16_t* svt_av2_dlf_early_plane(const PictureControlSet* pcs, int pli, int* stride) {
    AV2_COMMON* cm = pcs->ppcs->av2_cm;
    int         height;
    dlf_plane_dims(cm, pli, cm->mi_params.mi_cols, cm->mi_params.mi_rows, stride, &height);
    return pcs->dlf_bufs->plane[pli];
}

bool svt_av2_dlf_early_allowed(const PictureControlSet* pcs) {
    const SequenceControlSet* scs = pcs->scs;
    const AV2_COMMON*         cm  = pcs->ppcs->av2_cm;
    // With several threads the deblocking stage is short, and few rows are coded much before the last block
    if (svt_av2_dlf_early_mode == 0 && svt_av2_dlf_max_threads(pcs) > 1) {
        return false;
    }
    // Block copy reads samples of the current picture before deblocking, a recode would code the picture again
    return svt_av2_dlf_early_mode != 1 && scs->static_config.rtc && pcs->enc_mode >= ENC_M13 &&
        pcs->ppcs->dlf_ctrls.enabled && pcs->ppcs->dlf_ctrls.pick_from_q && !cm->features.allow_intrabc &&
        !cm->bridge_frame_info.is_bridge_frame && scs->static_config.max_bit_rate == 0 &&
        scs->static_config.rate_control_mode != SVT_AV2_RC_MODE_VBR &&
        (cm->mi_params.mi_rows + cm->mib_size - 1) / cm->mib_size <= DLF_EARLY_MAX_SB_ROWS &&
        cm->tiles.cols <= DLF_EARLY_MAX_TILE_COLS;
}

/*
The vertical edges of a superblock row, then its horizontal edges. Those of its top change lines of the row above, whose
vertical edges are done, and no edge reads or changes a sample of the row below. So the rows one after the other give the
same samples as the two passes over the picture. The row above is final after it. Its samples go back to the recon only
now: intra prediction reads the unfiltered lines next to a block, and all the blocks below that row are coded.
*/
bool svt_av2_dlf_early_row(PictureControlSet* pcs, struct macroblockd* xd) {
    AV2_COMMON* const        cm         = pcs->ppcs->av2_cm;
    const struct loopfilter* lf         = &cm->lf;
    const bool               is_16bit   = pcs->scs->static_config.encoder_bit_depth > SVT_EIGHT_BIT;
    const int                num_planes = av2_num_planes(cm);
    const int                row        = pcs->dlf_rows_done;
    const int                mi_cols    = cm->mi_params.mi_cols;
    const int                mi_rows    = cm->mi_params.mi_rows;
    if (row == 0) {
        if (!dlf_take_buffers(pcs)) {
            return false;
        }
        av2_pick_filter_level(cm, xd, NULL, NULL, NULL, 0, num_planes, 0, 0, 1);
        if (!lf->apply_deblocking_filter[0] && !lf->apply_deblocking_filter[1]) {
            return false;
        }
        av2_loop_filter_frame_init(cm, 0, num_planes);
    }
    PictureBufferDesc* recon_pic;
    svt_aom_get_recon_pic(pcs, &recon_pic, is_16bit);
    YV12_BUFFER_CONFIG recon16;
    dlf_wrap_yv12(&recon16, cm, pcs->dlf_bufs->plane, num_planes, mi_cols, mi_rows);
    for (int pli = 0; pli < num_planes; pli++) {
        dlf_load_plane(pcs->dlf_bufs->plane[pli],
                       recon16.strides[pli > 0],
                       dlf_sb_row_line(cm, row, pli),
                       AOMMIN(dlf_sb_row_line(cm, row + 1, pli), recon16.heights[pli > 0]),
                       recon_pic,
                       pli,
                       is_16bit);
    }
    dlf_reset_xd(xd, cm, num_planes);
    av2_loop_filter_vert_sb_row(&recon16, cm, xd, num_planes, row * cm->mib_size);
    av2_loop_filter_horz_sb_row(&recon16, cm, xd, num_planes, row * cm->mib_size);
    for (int pli = 0; pli < num_planes && row > 0; pli++) {
        dlf_store_plane(
            &recon16, dlf_sb_row_line(cm, row - 1, pli), dlf_sb_row_line(cm, row, pli), recon_pic, pli, is_16bit);
    }
    return true;
}

/*
Apply the deblocking filter to the reconstructed frame using the per-frame params
in cm->lf. The filter works on 16-bit samples, so this:
  1. builds a 16-bit shadow of the recon and loads the recon into it;
  2. sets up a throwaway block context, then filters the shadow in place;
  3. writes the filtered shadow back to the recon and frees everything.
No-op when no plane is enabled.
*/
SvtErrorType svt_av2_dlf_frame(SequenceControlSet* scs, PictureControlSet* pcs, struct macroblockd* xd,
                               DlfRunPass run_pass, void* run_ctx) {
    PictureParentControlSet* ppcs     = pcs->ppcs;
    AV2_COMMON*              av2cm    = ppcs->av2_cm;
    struct loopfilter* const lf       = &av2cm->lf;
    bool                     is_16bit = scs->static_config.encoder_bit_depth > SVT_EIGHT_BIT;

    if (!(lf->apply_deblocking_filter[0] || lf->apply_deblocking_filter[1] || lf->apply_deblocking_filter_u ||
          lf->apply_deblocking_filter_v)) {
        return SVT_ErrorNone;
    }

    PictureBufferDesc* recon_pic;
    svt_aom_get_recon_pic(pcs, &recon_pic, is_16bit);

    const int num_planes = av2_num_planes(av2cm);
    const int mi_cols    = av2cm->mi_params.mi_cols;
    const int mi_rows    = av2cm->mi_params.mi_rows;

    // 1. The search filters/restores its recon copy in place; the backup shadow still holds the
    //    pristine (unfiltered) recon, so wrap that and filter it here for real.
    YV12_BUFFER_CONFIG recon16;
    dlf_wrap_yv12(&recon16, av2cm, pcs->dlf_shadow_bak, num_planes, mi_cols, mi_rows);

    // 2. Reset the block context, then filter the shadow in place.
    dlf_reset_xd(xd, av2cm, num_planes);

    if (pcs->dlf_rows_done == 0 && !run_pass) {
        av2_loop_filter_frame(&recon16, av2cm, xd, 0, num_planes, 0);
    } else if (!av2cm->bridge_frame_info.is_bridge_frame) {
        av2_loop_filter_frame_init(av2cm, 0, num_planes);
        for (int pass = 0; pass < 2; pass++) {
            pcs->dlf_horz_pass     = pass == 1;
            pcs->dlf_next_unit     = 0;
            if (!run_pass) {
                svt_av2_dlf_units(pcs, xd);
                continue;
            }
            const SvtErrorType err = run_pass(pcs, run_ctx);
            if (err != SVT_ErrorNone) {
                return err;
            }
        }
    }

    // 3. Write the filtered shadow back to the recon. Of the rows filtered early only the last one is left.
    const int first_row = AOMMAX(pcs->dlf_rows_done - 1, 0);
    for (int pli = 0; pli < num_planes; pli++) {
        dlf_store_plane(
            &recon16, dlf_sb_row_line(av2cm, first_row, pli), recon16.heights[pli > 0], recon_pic, pli, is_16bit);
    }
    return SVT_ErrorNone;
}
