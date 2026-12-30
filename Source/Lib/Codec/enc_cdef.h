/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
 */
#ifndef enc_cdef_h
#define enc_cdef_h

#include "definitions.h"
#include "pcs.h"

#ifdef __cplusplus
extern "C" {
#endif
// Per-picture 16-bit CDEF shadows (recon + source)
void svt_aom_cdef_build_shadows(struct SequenceControlSet* scs, PictureControlSet* pcs);
void svt_aom_cdef_free_shadows(PictureControlSet* pcs);

// Per-thread block context (xd)
void* svt_aom_cdef_xd_alloc(void);
void  svt_aom_cdef_xd_free(void* xd);

void svt_av2_cdef_search(PictureControlSet* pcs, uint32_t segment_index);

// Early search, see PictureControlSet. Can blocks of this picture be searched while others are still coded?
bool svt_av2_cdef_early_allowed(const PictureControlSet* pcs);
void svt_av2_cdef_early_reset(PictureControlSet* pcs);
// Under enc_dec_sched_mutex: a block is coded (without deblocking), a superblock row is deblocked, take a ready block
// (-1: none)
void svt_av2_cdef_block_coded(PictureControlSet* pcs, uint32_t col, uint32_t row);
void svt_av2_cdef_row_deblocked(PictureControlSet* pcs, uint32_t row);
int  svt_av2_cdef_take_block(PictureControlSet* pcs);
void svt_av2_cdef_search_early(PictureControlSet* pcs, int block);
// For the tests: 0 when a thread is idle, 1 never, 2 as soon as a block is ready, 3 any of them at random
extern int svt_av2_cdef_early_mode;
void svt_av2_cdef_finish(PictureControlSet* pcs);
void svt_av2_cdef_frame(struct SequenceControlSet* scs, PictureControlSet* pcs, void* xd);
// The same filter on several threads: save the unfiltered border lines once, then filter the rows in any order. Without
// memory for the lines, init returns false. rows() filters rows until all are taken, and returns true in the thread that
// filtered the last one. The thread that called init passes first_row: row 0 is its own, so the picture cannot end, and
// its control set cannot get another picture, before that thread is in rows().
uint32_t svt_av2_cdef_apply_threads(const PictureControlSet* pcs);
bool     svt_av2_cdef_rows_init(struct SequenceControlSet* scs, PictureControlSet* pcs);
bool     svt_av2_cdef_rows(PictureControlSet* pcs, void* xd, bool first_row);
// For tests: 0 = by picture size, n = n threads at most
extern int svt_av2_cdef_apply_mode;
#ifdef __cplusplus
}
#endif
#endif // AV1_COMMON_CDEF_H_
