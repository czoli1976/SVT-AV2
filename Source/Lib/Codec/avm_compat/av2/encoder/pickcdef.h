/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */
/*clang-format off*/
#ifndef AVM_AV2_ENCODER_PICKCDEF_H_
#define AVM_AV2_ENCODER_PICKCDEF_H_

#include "avm_compat/av2/common/av2_common_int.h"
#include "avm_compat/av2/common/cdef.h"

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>

typedef enum {
    CDEF_FULL_SEARCH,
    CDEF_FAST_SEARCH_LVL1,
    CDEF_FAST_SEARCH_LVL2,
    CDEF_FAST_SEARCH_LVL3,
    CDEF_PICK_FROM_Q,
    CDEF_PICK_METHODS
} CDEF_PICK_METHOD;

// Planes that the search reads: the picture before CDEF and the source, with 8 or 16 bits per sample
typedef struct CdefSearchPlanes {
    const void* rec[3];
    const void* src[3];
    int         rec_stride[3];
    int         src_stride[3];
    bool        rec_16bit;
    bool        src_16bit;
} CdefSearchPlanes;

typedef struct CdefSearchContext {
    uint64_t (*mse[2])[TOTAL_STRENGTHS];
    uint8_t* skip;
    uint16_t cand_mask[2];
} CdefSearchContext;

// searched: blocks that are done already (can be NULL)
void av2_cdef_search(const CdefSearchPlanes* planes, AV2_COMMON* cm, CDEF_PICK_METHOD pick_method,
                     const uint8_t* searched, CdefSearchContext* ctx, int fbc_start, int fbc_end, int fbr_start,
                     int fbr_end);

void av2_cdef_finish(AV2_COMMON* cm, CDEF_PICK_METHOD pick_method, int rdmult, CdefSearchContext* ctx);

#ifdef __cplusplus
} // extern "C"
#endif
#endif // AVM_AV2_ENCODER_PICKCDEF_H_
