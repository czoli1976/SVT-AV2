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

#include "neighbor_arrays.h"
#include "enc_dec_process.h"
#include "dlf_process.h"
#include "common_dsp_rtcd.h"
#ifndef deblocking_filter_h
#define deblocking_filter_h
#ifdef __cplusplus
extern "C" {
#endif

// Forward-declared so the block context can be typed without pulling in blockd.h.
struct macroblockd;

// Per-picture 16-bit DLF shadows (recon + source + backup)
// When only the picture to filter is needed, it goes to buffers that are kept for the next picture. The rows that are already filtered are left out.
SvtErrorType svt_aom_dlf_build_shadows(struct SequenceControlSet* scs, PictureControlSet* pcs);
void         svt_aom_dlf_free_shadows(PictureControlSet* pcs);

// Per-thread block context (xd)
struct macroblockd* svt_aom_dlf_xd_alloc(void);
void                svt_aom_dlf_xd_free(struct macroblockd* xd);

void svt_av2_dlf_search(PictureControlSet* pcs, struct macroblockd* xd);

// Threads that the deblocking stage can use for a picture
uint32_t svt_av2_dlf_max_threads(const PictureControlSet* pcs);
// Early deblocking, see PictureControlSet. Can the rows of this picture be filtered while others are still coded?
bool svt_av2_dlf_early_allowed(const PictureControlSet* pcs);
// Filter the next superblock row, that is coded. False if there is nothing to filter in this picture.
bool svt_av2_dlf_early_row(PictureControlSet* pcs, struct macroblockd* xd);
// The 16-bit planes with the filtered rows
uint16_t* svt_av2_dlf_early_plane(const PictureControlSet* pcs, int pli, int* stride);
// For the tests: 0 when a thread is idle, 1 never, 2 as soon as a row is coded, 3 any of them at random, 4 as 2
// but the buffers cannot be allocated
extern int svt_av2_dlf_early_mode;

// Superblock rows (vertical edges) or columns (horizontal edges) of the current pass
int svt_av2_dlf_sb_units(const PictureControlSet* pcs);
// Filter the units of the current pass that no other thread has taken yet
void svt_av2_dlf_units(PictureControlSet* pcs, struct macroblockd* xd);
// Runs svt_av2_dlf_units() on several threads and returns when all units are filtered
typedef SvtErrorType (*DlfRunPass)(PictureControlSet* pcs, void* run_ctx);
// run_pass NULL: filter on the calling thread
SvtErrorType svt_av2_dlf_frame(struct SequenceControlSet* scs, PictureControlSet* pcs, struct macroblockd* xd,
                               DlfRunPass run_pass, void* run_ctx);

// Luma deblocking state for the MD trial deblock (partition search); svt_av2_dlf_search() resets it later.
void svt_av2_dlf_init_for_md(PictureControlSet* pcs);

#ifdef __cplusplus
}
#endif
#endif
