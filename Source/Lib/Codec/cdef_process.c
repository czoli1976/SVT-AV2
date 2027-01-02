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

#include <stdlib.h>
#include "aom_dsp_rtcd.h"
#include "definitions.h"
#include "enc_handle.h"
#include "cdef_process.h"
#include "deblocking_filter.h"
#include "dlf_process.h"
#include "enc_dec_results.h"
#include "svt_threads.h"
#include "reference_object.h"
#include "enc_cdef.h"
#include "enc_ccso.h"
#include "enc_dec_process.h"
#include "pic_buffer_desc.h"
#include "sequence_control_set.h"
#include "utility.h"
#include "pcs.h"
#include "resize.h"
#include "resize_util.h"

static void set_unscaled_input_16bit(PictureControlSet* pcs) {
    PictureBufferDesc* input_pic  = pcs->ppcs->enhanced_unscaled_pic;
    PictureBufferDesc* output_pic = pcs->input_frame16bit;
    uint16_t           ss_x       = pcs->ppcs->scs->subsampling_x;
    uint16_t           ss_y       = pcs->ppcs->scs->subsampling_y;
    svt_aom_copy_buffer_info(input_pic, pcs->input_frame16bit);
    if (input_pic->bit_depth == SVT_EIGHT_BIT) {
        svt_aom_convert_pic_8bit_to_16bit(input_pic, output_pic, ss_x, ss_y);
    } else {
        uint16_t* planes[3] = {
            (uint16_t*)output_pic->y_buffer, (uint16_t*)output_pic->u_buffer, (uint16_t*)output_pic->v_buffer};
        svt_aom_pack_2d_pic(input_pic, planes);
    }
}

// Segment index of the tasks that help to filter the picture once its strengths are known
#define CDEF_APPLY_TASK UINT32_MAX

/**************************************
 * Cdef Context
 **************************************/
typedef struct CdefContext {
    Fifo* cdef_input_fifo_ptr;
    Fifo* cdef_output_fifo_ptr;
    // Sends the filter tasks back to the CDEF threads
    Fifo* cdef_feedback_fifo_ptr;
    // Per-thread CDEF block context (opaque MACROBLOCKD), allocated once in the ctor.
    void* cdef_xd;
} CdefContext;

static void cdef_context_dctor(Ptr p) {
    ThreadContext* thread_ctx = (ThreadContext*)p;
    CdefContext*   obj        = (CdefContext*)thread_ctx->priv;
    svt_aom_cdef_xd_free(obj->cdef_xd);
    SVT_FREE_ARRAY(obj);
}

/******************************************************
 * Cdef Context Constructor
 ******************************************************/
SvtErrorType svt_aom_cdef_context_ctor(ThreadContext* thread_ctx, const EncHandle* enc_handle_ptr, int index) {
    CdefContext* cdef_ctx;
    SVT_CALLOC_ARRAY(cdef_ctx, 1);
    thread_ctx->priv  = cdef_ctx;
    thread_ctx->dctor = cdef_context_dctor;

    // Input/Output System Resource Manager FIFOs
    cdef_ctx->cdef_input_fifo_ptr  = svt_system_resource_get_consumer_fifo(enc_handle_ptr->dlf_results_resource_ptr,
                                                                           index);
    cdef_ctx->cdef_output_fifo_ptr = svt_system_resource_get_producer_fifo(enc_handle_ptr->cdef_results_resource_ptr,
                                                                           index);

    cdef_ctx->cdef_feedback_fifo_ptr = svt_system_resource_get_producer_fifo(
        enc_handle_ptr->dlf_results_resource_ptr, enc_handle_ptr->scs_instance->scs->dlf_process_init_count + index);

    // Per-thread CDEF block context, allocated once at init.
    cdef_ctx->cdef_xd = svt_aom_cdef_xd_alloc();
    return SVT_ErrorNone;
}

// There is always a free object for the tasks: a picture has cdef_process_init_count - 1 of them at most in the queue
static SvtErrorType post_apply_tasks(Fifo* fifo, ObjectWrapper* pcs_wrapper, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        ObjectWrapper* wrapper = NULL;
        SvtErrorType   err     = svt_get_empty_object(fifo, &wrapper);
        if (err != SVT_ErrorNone) {
            return err;
        }
        DlfResults* task    = (DlfResults*)wrapper->object_ptr;
        task->pcs_wrapper   = pcs_wrapper;
        task->segment_index = CDEF_APPLY_TASK;
        err                 = svt_post_full_object(wrapper);
        if (err != SVT_ErrorNone) {
            svt_release_object(wrapper);
            return err;
        }
    }
    return SVT_ErrorNone;
}

/******************************************************
 * CDEF Kernel
 ******************************************************/
SvtErrorType svt_aom_cdef_kernel_iter(void* context) {
    // Context & SCS & PCS
    CdefContext*        context_ptr = (CdefContext*)context;
    PictureControlSet*  pcs;
    SequenceControlSet* scs;

    //// Input
    ObjectWrapper* dlf_results_wrapper = NULL;
    DlfResults*    dlf_results;

    //// Output
    ObjectWrapper* cdef_results_wrapper = NULL;
    CdefResults*   cdef_results;

    // Get DLF Results
    const SvtErrorType status = svt_get_full_object(context_ptr->cdef_input_fifo_ptr, &dlf_results_wrapper);
    if (status != SVT_ErrorNone) {
        return status;
    }

        dlf_results                   = (DlfResults*)dlf_results_wrapper->object_ptr;
        pcs                           = (PictureControlSet*)dlf_results->pcs_wrapper->object_ptr;

        // Help to filter the picture. A task can come late, when all rows are taken or even when the picture is done and
        // its control set has another one: it only uses the control set once it has a row, that keeps the picture here.
        const bool apply_task = dlf_results->segment_index == CDEF_APPLY_TASK;
        if (apply_task) {
            svt_block_on_mutex(pcs->cdef_search_mutex);
            pcs->cdef_apply_tasks--;
            svt_release_mutex(pcs->cdef_search_mutex);
            if (!svt_av2_cdef_rows(pcs, context_ptr->cdef_xd, false)) {
                svt_release_object(dlf_results_wrapper);
                return SVT_ErrorNone;
            }
        }
        PictureParentControlSet* ppcs = pcs->ppcs;
        scs                           = pcs->scs;

        // A share of the deblocking, that runs before the CDEF stage of the picture
        if (dlf_results->segment_index == DLF_FILTER_TASK) {
            Handle task_done = pcs->dlf_task_done;
            svt_av2_dlf_units(pcs, context_ptr->cdef_xd);
            svt_release_object(dlf_results_wrapper);
            svt_post_semaphore(task_done);
            return SVT_ErrorNone;
        }

        const uint32_t rest_segment_count = scs->rest_segment_column_count * scs->rest_segment_row_count;
#if CONFIG_SINGLE_THREAD_KERNEL
        enum { MAX_REST_SEGMENTS = 54 };

        ObjectWrapper* reserved_results[MAX_REST_SEGMENTS] = {NULL};
        const bool     final_segment = pcs->tot_seg_searched_cdef + 1 == pcs->cdef_segments_total_count;
        if (scs->lp == 1 && final_segment) {
            if (rest_segment_count > MAX_REST_SEGMENTS) {
                svt_release_object(dlf_results_wrapper);
                return SVT_ErrorBadParameter;
            }
            uint32_t reserved_count = 0;
            for (; reserved_count < rest_segment_count; ++reserved_count) {
                const SvtErrorType reserve_status = svt_get_empty_object(context_ptr->cdef_output_fifo_ptr,
                                                                         &reserved_results[reserved_count]);
                if (reserve_status != SVT_ErrorNone) {
                    while (reserved_count > 0) {
                        svt_release_object(reserved_results[--reserved_count]);
                    }
                    return svt_handle_input_backpressure(
                        context_ptr->cdef_input_fifo_ptr, dlf_results_wrapper, reserve_status);
                }
            }
        }
#endif

        bool                is_16bit                   = scs->static_config.encoder_bit_depth > SVT_EIGHT_BIT;
        Av1Common* cm                         = pcs->ppcs->av1_cm;
        CdefInfo*           av2_cdef          = &pcs->ppcs->av2_cm->cdef_info;
        CdefSearchControls* cdef_search_ctrls = &pcs->ppcs->cdef_search_ctrls;
        if (!apply_task && !cdef_search_ctrls->use_reference_cdef_fs && !cdef_search_ctrls->use_qp_strength) {
            if (scs->seq_header.cdef_level && pcs->ppcs->cdef_level) {
                // Per-segment CDEF strength search (fills the shared per-block MSE).
                svt_av2_cdef_search(pcs, dlf_results->segment_index);
            }
        }
        //all seg based search is done. update total processed segments. if all done, finish the search and perfrom application.
        svt_block_on_mutex(pcs->cdef_search_mutex);
        // The thread that filtered the last row of the picture ends the stage
        if (!apply_task) {
            ++pcs->tot_seg_searched_cdef;
        }
        if (apply_task || pcs->tot_seg_searched_cdef == pcs->cdef_segments_total_count) {
            // Copy pre-CDEF luma recon for CCSO's classifier
            if (!apply_task && ppcs->ccso_ctrls.enabled) {
                svt_aom_ccso_build_ext_rec_y(scs, pcs);
            }

            if (apply_task) {
                // The strengths are set and all rows are filtered
            } else if (scs->seq_header.cdef_level && pcs->ppcs->cdef_level) {
                // Once all segments are searched: pick the frame's strengths (joint
                // RD search, or the QP / reference shortcut) in a single call.
                svt_av2_cdef_finish(pcs);
                // The searches of the later in-loop filters (CCSO, LR, GDF) and the TIP output decision read the
                // CDEF output, so it must be applied for them too, not only when the recon is kept
                if (ppcs->enable_restoration || ppcs->ccso_ctrls.enabled || ppcs->av2_cm->seq_params.enable_gdf ||
                    allow_tip_direct_output(ppcs->av2_cm) || svt_aom_pic_is_ref(pcs->ppcs) ||
                    scs->static_config.recon_enabled || scs->static_config.stat_report) {
                    // Do application iff there are non-zero filters
                    if (av2_cdef->cdef_strengths[0] != 0 || av2_cdef->cdef_uv_strengths[0] != 0 ||
                        av2_cdef->nb_cdef_strengths != 1) {
                        const uint32_t threads = svt_av2_cdef_apply_threads(pcs);
                        if (threads > 1 && svt_av2_cdef_rows_init(scs, pcs)) {
                            // Other CDEF threads can help. The rows do not wait for them: this thread takes rows too.
                            // Row 0 is its own from the start: until it is filtered, the others cannot end the stage.
                            const uint32_t new_tasks = threads - 1 - AOMMIN(pcs->cdef_apply_tasks, threads - 1);
                            pcs->cdef_apply_tasks += new_tasks;
                            svt_release_mutex(pcs->cdef_search_mutex);
                            const SvtErrorType err = post_apply_tasks(
                                context_ptr->cdef_feedback_fifo_ptr, dlf_results->pcs_wrapper, new_tasks);
                            const bool last_row = svt_av2_cdef_rows(pcs, context_ptr->cdef_xd, true);
                            if (err != SVT_ErrorNone || !last_row) {
                                svt_release_object(dlf_results_wrapper);
                                return err;
                            }
                            svt_block_on_mutex(pcs->cdef_search_mutex);
                        } else {
                            svt_av2_cdef_frame(scs, pcs, context_ptr->cdef_xd);
                        }
                    }
                }
            } else {
                av2_cdef->nb_cdef_strengths              = 1;
                av2_cdef->cdef_strengths[0]              = 0;
                av2_cdef->cdef_uv_strengths[0]           = 0;
                av2_cdef->cdef_frame_enable              = 0;
            }

            // 8-bit encodes run CCSO on their 8-bit recon and source: the CDEF shadows go before it
            if (!is_16bit) {
                svt_aom_cdef_free_shadows(pcs);
            }

            // CCSO runs after CDEF
            if (ppcs->ccso_ctrls.enabled) {
                svt_av2_ccso_search_and_frame(scs, pcs, context_ptr->cdef_xd);
                svt_aom_ccso_free_ext_rec_y(pcs);
            }

            // Search + apply are done for this picture; release the shared 16-bit CDEF shadows.
            svt_aom_cdef_free_shadows(pcs);

            //restoration prep
            bool is_lr = ppcs->enable_restoration;
            // GDF has its own seq-level flag and can run even when LR's enable_restoration is off for
            // this frame (see rest_process.c) - it still needs this same stripe-boundary context, so
            // the save must fire for either tool, not just LR.
            bool needs_boundary_save = (ppcs->enable_restoration || ppcs->gdf_ctrls.enabled);
            if (needs_boundary_save) {
                svt_av2_loop_restoration_save_boundary_lines(cm->frame_to_show, cm, 1);
            }
            if (is_lr && is_16bit) {
                set_unscaled_input_16bit(pcs);
            }

            if (scs->static_config.resize_mode != RESIZE_NONE) {
                PictureBufferDesc* recon = NULL;
                svt_aom_get_recon_pic(pcs, &recon, is_16bit);
                recon->width  = pcs->ppcs->render_width;
                recon->height = pcs->ppcs->render_height;
                if (is_lr) {
                    PictureBufferDesc* input_pic = is_16bit ? pcs->input_frame16bit : pcs->ppcs->enhanced_unscaled_pic;

                    svt_aom_assert_err(pcs->scaled_input_pic == NULL, "pcs_ptr->scaled_input_pic is not desctoried!");
                    PictureBufferDesc* scaled_input_pic = NULL;
                    // downscale input picture if recon is resized
                    bool is_resized = recon->width != input_pic->width || recon->height != input_pic->height;
                    if (is_resized) {
                        resize_params_type spr_params = {recon->width, recon->height};
                        svt_aom_downscaled_source_buffer_desc_ctor(&scaled_input_pic, input_pic, spr_params);
                        svt_aom_resize_frame(input_pic,
                                             scaled_input_pic,
                                             scs->static_config.encoder_bit_depth,
                                             av1_num_planes(&scs->seq_header.color_config),
                                             scs->subsampling_x,
                                             scs->subsampling_y,
                                             input_pic->packed_flag,
                                             PICTURE_BUFFER_DESC_FULL_MASK,
                                             0); // is_2bcompress
                        pcs->scaled_input_pic = scaled_input_pic;
                    }
                }
            }

            pcs->rest_segments_column_count = scs->rest_segment_column_count;
            pcs->rest_segments_row_count    = scs->rest_segment_row_count;
            pcs->rest_segments_total_count  = (uint16_t)rest_segment_count;
            pcs->tot_seg_searched_rest      = 0;
            pcs->rest_extend_flag[0]        = false;
            pcs->rest_extend_flag[1]        = false;
            pcs->rest_extend_flag[2]        = false;

            uint32_t segment_index;
            for (segment_index = 0; segment_index < pcs->rest_segments_total_count; ++segment_index) {
                // Get Empty Cdef Results to Rest
                cdef_results_wrapper = NULL;
#if CONFIG_SINGLE_THREAD_KERNEL
                if (scs->lp == 1) {
                    cdef_results_wrapper = reserved_results[segment_index];
                } else
#endif
                {
                    const SvtErrorType return_error = svt_get_empty_object(context_ptr->cdef_output_fifo_ptr,
                                                                           &cdef_results_wrapper);
                    if (return_error != SVT_ErrorNone) {
                        svt_release_mutex(pcs->cdef_search_mutex);
                        svt_release_object(dlf_results_wrapper);
                        return return_error;
                    }
                }
                cdef_results                = (struct CdefResults*)cdef_results_wrapper->object_ptr;
                cdef_results->pcs_wrapper   = dlf_results->pcs_wrapper;
                cdef_results->segment_index = segment_index;
                // Post Cdef Results
                const SvtErrorType return_error = svt_post_full_object(cdef_results_wrapper);
                if (return_error != SVT_ErrorNone) {
#if CONFIG_SINGLE_THREAD_KERNEL
                    if (scs->lp == 1) {
                        for (uint32_t unwind_index = rest_segment_count; unwind_index > segment_index; --unwind_index) {
                            svt_release_object(reserved_results[unwind_index - 1]);
                        }
                    } else
#endif
                    {
                        svt_release_object(cdef_results_wrapper);
                    }
                    svt_release_mutex(pcs->cdef_search_mutex);
                    svt_release_object(dlf_results_wrapper);
                    return return_error;
                }
            }
        }
        svt_release_mutex(pcs->cdef_search_mutex);

        // Release Dlf Results
        svt_release_object(dlf_results_wrapper);
        return SVT_ErrorNone;
}

void* svt_aom_cdef_kernel(void* input_ptr) {
    ThreadContext* thread_ctx = (ThreadContext*)input_ptr;
    for (;;) {
        if (svt_aom_cdef_kernel_iter(thread_ctx->priv) == SVT_NoErrorFifoShutdown) {
            return NULL;
        }
    }
}
