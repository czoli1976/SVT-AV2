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

void svt_av2_cdef_search(struct SequenceControlSet* scs, PictureControlSet* pcs, uint32_t segment_index, void* xd);
void svt_av2_cdef_finish(PictureControlSet* pcs);
void svt_av2_cdef_frame(struct SequenceControlSet* scs, PictureControlSet* pcs, void* xd);
// The same filter on several threads: save the unfiltered border lines once, then filter the rows in any order. Without
// memory for the lines, init returns false. rows() filters rows until all are taken, and returns true in the thread that
// filtered the last one.
uint32_t svt_av2_cdef_apply_threads(const PictureControlSet* pcs);
bool     svt_av2_cdef_rows_init(struct SequenceControlSet* scs, PictureControlSet* pcs);
bool     svt_av2_cdef_rows(PictureControlSet* pcs, void* xd);
// For tests: 0 = by picture size, n = n threads at most
extern int svt_av2_cdef_apply_mode;
#ifdef __cplusplus
}
#endif
#endif // AV1_COMMON_CDEF_H_
