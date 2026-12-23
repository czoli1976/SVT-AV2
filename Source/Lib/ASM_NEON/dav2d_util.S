/******************************************************************************
 * Copyright © 2018, VideoLAN and dav2d authors
 * Copyright © 2015 Martin Storsjo
 * Copyright © 2015 Janne Grunau
 * Copyright © 2026 Arm Limited
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
 * ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *****************************************************************************/

#ifndef DAV2D_SRC_ARM_64_UTIL_S
#define DAV2D_SRC_ARM_64_UTIL_S

// Taken from dav2d (https://code.videolan.org/videolan/dav2d), commit 7090378,
// src/arm/64/util.S. Only the macros that dav2d_itx.S needs are kept.

// Keep these symbols apart from the dav1d ones in itx.S.
#if !defined(__APPLE__) || defined(ARCH_X86_64)
#define PRIVATE_PREFIX svt_dav2d_
#else
#define PRIVATE_PREFIX _svt_dav2d_
#endif

#include "dav1d_asm.S"

#ifndef __has_feature
#define __has_feature(x) 0
#endif

.macro  ldrel rd, raddr, val, offset=0
#if defined(__APPLE__)
        adrp            \raddr, \val+(\offset)@PAGE
        ldr             \rd, [\raddr, \val+(\offset)@PAGEOFF]
#elif defined(_MSC_VER)
        movrel          \raddr, \val, \offset
        ldr             \rd, [\raddr]
#elif __has_feature(hwaddress_sanitizer)
        adrp            \raddr, :pg_hi21_nc:\val+(\offset)
        movk            \raddr, #:prel_g3:\val+0x100000000
        ldr             \rd, [\raddr, :lo12:\val+(\offset)]
#else
        adrp            \raddr, \val+(\offset)
        ldr             \rd, [\raddr, :lo12:\val+(\offset)]
#endif
.endm

.macro  movrel rd, val, offset=0
#if defined(__APPLE__)
  .if \offset < 0
        adrp            \rd, \val@PAGE
        add             \rd, \rd, \val@PAGEOFF
        sub             \rd, \rd, -(\offset)
  .else
        adrp            \rd, \val+(\offset)@PAGE
        add             \rd, \rd, \val+(\offset)@PAGEOFF
  .endif
#elif defined(_WIN32)
  .if \offset < 0
        adrp            \rd, \val
        add             \rd, \rd, :lo12:\val
        sub             \rd, \rd, -(\offset)
  .else
        adrp            \rd, \val+(\offset)
        add             \rd, \rd, :lo12:\val+(\offset)
  .endif
#elif __has_feature(hwaddress_sanitizer)
        adrp            \rd, :pg_hi21_nc:\val+(\offset)
        movk            \rd, #:prel_g3:\val+0x100000000
        add             \rd, \rd, :lo12:\val+(\offset)
#else
        adrp            \rd, \val+(\offset)
        add             \rd, \rd, :lo12:\val+(\offset)
#endif
.endm

.macro  transpose_4x4h  d0, d1, d2, d3, s0, s1, s2, s3, t4, t5, t6, t7
        trn1            \t4\().4h,  \s0\().4h,  \s1\().4h
        trn2            \t5\().4h,  \s0\().4h,  \s1\().4h
        trn1            \t6\().4h,  \s2\().4h,  \s3\().4h
        trn2            \t7\().4h,  \s2\().4h,  \s3\().4h

        trn1            \d0\().2s,  \t4\().2s,  \t6\().2s
        trn2            \d2\().2s,  \t4\().2s,  \t6\().2s
        trn1            \d1\().2s,  \t5\().2s,  \t7\().2s
        trn2            \d3\().2s,  \t5\().2s,  \t7\().2s
.endm

.macro load_2_strided dst0, dst1, ptr, out_ptr, stride, inc=0
        ldr             \dst0, [\ptr]
        ldr             \dst1, [\ptr, \stride]
  .if \inc
        add             \out_ptr, \ptr, \stride, lsl #1
  .endif
.endm

.macro load_4_strided dst0, dst1, dst2, dst3, ptr, out_ptr, stride, inc=0
        ldr             \dst0, [\ptr]
        ldr             \dst1, [\ptr, \stride]
        add             \out_ptr, \ptr, \stride, lsl #1
        ldr             \dst2, [\out_ptr]
        ldr             \dst3, [\out_ptr, \stride]
  .if \inc
        add             \out_ptr, \out_ptr, \stride, lsl #1
  .endif
.endm

.macro load_8_strided dst0, dst1, dst2, dst3, dst4, dst5, dst6, dst7, ptr, out_ptr, stride, inc=0
        load_4_strided  \dst0, \dst1, \dst2, \dst3, \ptr, \out_ptr, \stride, 1
        load_4_strided  \dst4, \dst5, \dst6, \dst7, \out_ptr, \out_ptr, \stride, \inc
.endm

.macro store_4_strided dst0, dst1, dst2, dst3, ptr, out_ptr, stride, inc=0
        str             \dst0, [\ptr]
        str             \dst1, [\ptr, \stride]
        add             \out_ptr, \ptr, \stride, lsl #1
        str             \dst2, [\out_ptr]
        str             \dst3, [\out_ptr, \stride]
  .if \inc
        add             \out_ptr, \out_ptr, \stride, lsl #1
  .endif
.endm

.macro store_8_strided dst0, dst1, dst2, dst3, dst4, dst5, dst6, dst7, ptr, out_ptr, stride, inc=0
        store_4_strided \dst0, \dst1, \dst2, \dst3, \ptr, \out_ptr, \stride, 1
        store_4_strided \dst4, \dst5, \dst6, \dst7, \out_ptr, \out_ptr, \stride, \inc
.endm

.macro shift_4x4s dst0, dst1, dst2, dst3, src0, src1, src2, src3, vshift
        srshl           \dst0\().4s, \src0\().4s, \vshift\().4s
        srshl           \dst1\().4s, \src1\().4s, \vshift\().4s
        srshl           \dst2\().4s, \src2\().4s, \vshift\().4s
        srshl           \dst3\().4s, \src3\().4s, \vshift\().4s
.endm

.macro shift_and_narrow_4x4s dst0, dst1, dst2, dst3, src0, src1, src2, src3, vshift
        shift_4x4s      \dst0, \dst1, \dst2, \dst3, \src0, \src1, \src2, \src3, \vshift
        sqxtn           \dst0\().4h, \dst0\().4s
        sqxtn           \dst1\().4h, \dst1\().4s
        sqxtn           \dst2\().4h, \dst2\().4s
        sqxtn           \dst3\().4h, \dst3\().4s
.endm

#endif /* DAV2D_SRC_ARM_64_UTIL_S */
