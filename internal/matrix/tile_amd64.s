//go:build amd64 && !purego

#include "textflag.h"

// Shared float32 constants for AVX-512 transcendentals and LayerNorm.
DATA ·c512+0(SB)/4, $0xc2d00000  // -104.0 (exp clamp low -> VSCALEFPS exact 0.0)
DATA ·c512+4(SB)/4, $0x42b0c0a5  // +88.37626 (exp clamp high)
DATA ·c512+8(SB)/4, $0x3fb8aa3b  // log2(e) = 1.44269504
DATA ·c512+12(SB)/4, $0x3f317200 // ln2_hi = 0.693145751953125
DATA ·c512+16(SB)/4, $0x35bfbe8e // ln2_lo = 1.428606765330187e-6
DATA ·c512+20(SB)/4, $0x3ab60b61 // c6 = 1/720
DATA ·c512+24(SB)/4, $0x3c088889 // c5 = 1/120
DATA ·c512+28(SB)/4, $0x3d2aaaab // c4 = 1/24
DATA ·c512+32(SB)/4, $0x3e2aaaab // c3 = 1/6
DATA ·c512+36(SB)/4, $0x3f000000 // c2 = 0.5 (also half)
DATA ·c512+40(SB)/4, $0x3f800000 // 1.0
DATA ·c512+44(SB)/4, $0x40000000 // 2.0
DATA ·c512+48(SB)/4, $0x3f3504f3 // 1/sqrt(2) = 0.70710678
DATA ·c512+52(SB)/4, $0x7fffffff // abs mask
DATA ·c512+56(SB)/4, $0x80000000 // sign mask
DATA ·c512+60(SB)/4, $0x3ea7ba05 // A&S 7.1.26 p = 0.3275911
DATA ·c512+64(SB)/4, $0x3e827906 // a1 = 0.254829592
DATA ·c512+68(SB)/4, $0xbe91a98e // a2 = -0.284496736
DATA ·c512+72(SB)/4, $0x3fb5f0e3 // a3 = 1.421413741
DATA ·c512+76(SB)/4, $0xbfba00e3 // a4 = -1.453152027
DATA ·c512+80(SB)/4, $0x3f87dc22 // a5 = 1.061405429
DATA ·c512+84(SB)/4, $0x00000000 // reserved
DATA ·c512+88(SB)/4, $0x41800000 // 16.0 (max |x|/sqrt(2) where erfc==0 cleanly for +Inf)
GLOBL ·c512(SB), RODATA|NOPTR, $92

// Shared float64 constants for 2-pass centered LayerNorm statistics.
DATA ·c512f64+0(SB)/8, $0x3ff0000000000000 // 1.0 (float64)
DATA ·c512f64+8(SB)/8, $0x3ee4f8b588e368f1 // eps = 1e-5 (float64)
GLOBL ·c512f64(SB), RODATA|NOPTR, $16

// A short final tile duplicates its last row for both reads and writes.
#define ROWS \
	LEAQ (AX)(CX*4), BX; \
	CMPQ R8, $2; \
	CMOVQCS AX, BX; \
	LEAQ (BX)(CX*4), DX; \
	CMPQ R8, $3; \
	CMOVQCS BX, DX; \
	LEAQ (DX)(CX*4), SI; \
	CMPQ R8, $4; \
	CMOVQCS DX, SI; \
	LEAQ (SI)(CX*4), DI; \
	CMPQ R8, $5; \
	CMOVQCS SI, DI; \
	LEAQ (DI)(CX*4), R9; \
	CMPQ R8, $6; \
	CMOVQCS DI, R9

#define ZERO(a,b,c,d) \
	VPXORD a, a, a; \
	VPXORD b, b, b; \
	VPXORD c, c, c; \
	VPXORD d, d, d

#define ZERO_ALL \
	ZERO(Z0, Z1, Z2, Z3); \
	ZERO(Z4, Z5, Z6, Z7); \
	ZERO(Z8, Z9, Z10, Z11); \
	ZERO(Z12, Z13, Z14, Z15); \
	ZERO(Z16, Z17, Z18, Z19); \
	ZERO(Z20, Z21, Z22, Z23)

#define LOAD_MASK(reg) \
	KMOVW reg, K1; \
	SHRQ $16, reg; \
	KMOVW reg, K2; \
	SHRQ $16, reg; \
	KMOVW reg, K3; \
	SHRQ $16, reg; \
	KMOVW reg, K4

#define FMA(w,x,y) VFMADD231PS w, x, y
#define DOT(w,x,y) VPDPBUSD w, x, y

#define DOT4(breg, op, a,b,c,d) \
	op(Z24, breg, a); \
	op(Z25, breg, b); \
	op(Z26, breg, c); \
	op(Z27, breg, d)

// Rotate broadcasts across Z28..Z31 ahead of the 4-way MACs so broadcast load
// latency is fully hidden behind the previous row's execution.
#define REDUCE_STEP(broadcast, op, wOff, kOff) \
	VMOVUPS (wOff+0)(R10), Z24; \
	VMOVUPS (wOff+64)(R10), Z25; \
	broadcast kOff(AX)(R11*4), Z28; \
	VMOVUPS (wOff+128)(R10), Z26; \
	VMOVUPS (wOff+192)(R10), Z27; \
	broadcast kOff(BX)(R11*4), Z29; \
	DOT4(Z28, op, Z0, Z1, Z2, Z3); \
	broadcast kOff(DX)(R11*4), Z30; \
	DOT4(Z29, op, Z4, Z5, Z6, Z7); \
	broadcast kOff(SI)(R11*4), Z31; \
	DOT4(Z30, op, Z8, Z9, Z10, Z11); \
	broadcast kOff(DI)(R11*4), Z28; \
	DOT4(Z31, op, Z12, Z13, Z14, Z15); \
	broadcast kOff(R9)(R11*4), Z29; \
	DOT4(Z28, op, Z16, Z17, Z18, Z19); \
	DOT4(Z29, op, Z20, Z21, Z22, Z23)

#define DEQUANTIZE(a,b,c,d) \
	VPADDD Z24, a, a; \
	VPADDD Z25, b, b; \
	VPADDD Z26, c, c; \
	VPADDD Z27, d, d; \
	VCVTDQ2PS a, a; \
	VCVTDQ2PS b, b; \
	VCVTDQ2PS c, c; \
	VCVTDQ2PS d, d; \
	VMULPS Z28, a, a; \
	VMULPS Z29, b, b; \
	VMULPS Z30, c, c; \
	VMULPS Z31, d, d

#define STORE_MASKED(to, a,b,c,d) \
	VMOVUPS a, K1, 0(to); \
	VMOVUPS b, K2, 64(to); \
	VMOVUPS c, K3, 128(to); \
	VMOVUPS d, K4, 192(to)

#define LOAD_MASKED(from, a,b,c,d) \
	VMOVUPS.Z 0(from), K1, a; \
	VMOVUPS.Z 64(from), K2, b; \
	VMOVUPS.Z 128(from), K3, c; \
	VMOVUPS.Z 192(from), K4, d

#define FINISH_MASKED(strideOff, maskOff) \
	MOVQ maskOff(FP), R12; \
	LOAD_MASK(R12); \
	MOVQ dst+0(FP), AX; \
	MOVQ strideOff(FP), CX; \
	ROWS; \
	STORE_MASKED(AX, Z0, Z1, Z2, Z3); \
	STORE_MASKED(BX, Z4, Z5, Z6, Z7); \
	STORE_MASKED(DX, Z8, Z9, Z10, Z11); \
	STORE_MASKED(SI, Z12, Z13, Z14, Z15); \
	STORE_MASKED(DI, Z16, Z17, Z18, Z19); \
	STORE_MASKED(R9, Z20, Z21, Z22, Z23); \
	VZEROUPPER; \
	RET

TEXT ·intTile512(SB),NOSPLIT,$0-80
	MOVQ x+8(FP), AX
	MOVQ w+16(FP), R10
	MOVQ groups+24(FP), CX
	MOVQ rows+40(FP), R8
	ROWS
	XORQ R11, R11
	ZERO_ALL
	MOVQ CX, R12
	ANDQ $-2, R12
	JE int512_tail
int512_loop2:
	REDUCE_STEP(VPBROADCASTD, DOT, 0, 0)
	REDUCE_STEP(VPBROADCASTD, DOT, 256, 4)
	ADDQ $512, R10
	ADDQ $2, R11
	CMPQ R11, R12
	JNE int512_loop2
int512_tail:
	CMPQ R11, CX
	JE int512_dequant
	REDUCE_STEP(VPBROADCASTD, DOT, 0, 0)
int512_dequant:

	MOVQ sums+48(FP), R10
	MOVQ scales+56(FP), R11
	MOVL negZero+64(FP), R12
	VPBROADCASTD R12, Z28
	VPMULLD 0(R10), Z28, Z24
	VPMULLD 64(R10), Z28, Z25
	VPMULLD 128(R10), Z28, Z26
	VPMULLD 192(R10), Z28, Z27
	VBROADCASTSS xScale+68(FP), Z29
	VMULPS 0(R11), Z29, Z28
	VMULPS 128(R11), Z29, Z30
	VMULPS 192(R11), Z29, Z31
	VMULPS 64(R11), Z29, Z29
	DEQUANTIZE(Z0, Z1, Z2, Z3)
	DEQUANTIZE(Z4, Z5, Z6, Z7)
	DEQUANTIZE(Z8, Z9, Z10, Z11)
	DEQUANTIZE(Z12, Z13, Z14, Z15)
	DEQUANTIZE(Z16, Z17, Z18, Z19)
	DEQUANTIZE(Z20, Z21, Z22, Z23)
	FINISH_MASKED(stride+32, colMask+72)

TEXT ·floatTile512(SB),NOSPLIT,$0-56
	MOVQ x+8(FP), AX
	MOVQ w+16(FP), R10
	MOVQ groups+24(FP), CX
	MOVQ rows+40(FP), R8
	ROWS
	XORQ R11, R11
	ZERO_ALL
	MOVQ CX, R12
	ANDQ $-2, R12
	JE flt512_tail
flt512_loop2:
	REDUCE_STEP(VBROADCASTSS, FMA, 0, 0)
	REDUCE_STEP(VBROADCASTSS, FMA, 256, 4)
	ADDQ $512, R10
	ADDQ $2, R11
	CMPQ R11, R12
	JNE flt512_loop2
flt512_tail:
	CMPQ R11, CX
	JE flt512_done
	REDUCE_STEP(VBROADCASTSS, FMA, 0, 0)
flt512_done:
	FINISH_MASKED(stride+32, colMask+48)

TEXT ·floatAccum512(SB),NOSPLIT,$0-64
	MOVQ colMask+56(FP), R12
	LOAD_MASK(R12)
	MOVQ dst+0(FP), AX
	MOVQ dstStride+40(FP), CX
	MOVQ rows+48(FP), R8
	ROWS
	LOAD_MASKED(AX, Z0, Z1, Z2, Z3)
	LOAD_MASKED(BX, Z4, Z5, Z6, Z7)
	LOAD_MASKED(DX, Z8, Z9, Z10, Z11)
	LOAD_MASKED(SI, Z12, Z13, Z14, Z15)
	LOAD_MASKED(DI, Z16, Z17, Z18, Z19)
	LOAD_MASKED(R9, Z20, Z21, Z22, Z23)

	MOVQ x+8(FP), AX
	MOVQ w+16(FP), R10
	MOVQ xStride+32(FP), CX
	ROWS
	MOVQ groups+24(FP), CX
	XORQ R11, R11
	MOVQ CX, R12
	ANDQ $-2, R12
	JE fltacc512_tail
fltacc512_loop2:
	REDUCE_STEP(VBROADCASTSS, FMA, 0, 0)
	REDUCE_STEP(VBROADCASTSS, FMA, 256, 4)
	ADDQ $512, R10
	ADDQ $2, R11
	CMPQ R11, R12
	JNE fltacc512_loop2
fltacc512_tail:
	CMPQ R11, CX
	JE fltacc512_done
	REDUCE_STEP(VBROADCASTSS, FMA, 0, 0)
fltacc512_done:
	FINISH_MASKED(dstStride+40, colMask+56)

TEXT ·range16(SB),NOSPLIT,$0-32
	MOVQ x+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ lo+16(FP), DX
	MOVQ hi+24(FP), BX
	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	KXORW K1, K1, K1
extrema512:
	VMOVUPS (AX), Z2
	VMINPS Z2, Z0, Z0
	VMAXPS Z2, Z1, Z1
	VCMPPS $3, Z2, Z2, K2
	KORW K2, K1, K1
	ADDQ $64, AX
	SUBQ $16, CX
	JNE extrema512
	VMOVUPS Z0, (DX)
	VMOVUPS Z1, (BX)
	KMOVW K1, R8
	TESTL R8, R8
	JE range16_ok
	MOVL $0x7fc00000, (DX)
	MOVL $0x7fc00000, (BX)
range16_ok:
	VZEROUPPER
	RET

TEXT ·quantize16(SB),NOSPLIT,$0-32
	MOVQ dst+0(FP), DX
	MOVQ x+8(FP), AX
	MOVQ n+16(FP), CX
	VBROADCASTSS scale+24(FP), Z0
	MOVL zero+28(FP), BX
	VPBROADCASTD BX, Z1
	VPXORD Z2, Z2, Z2
	MOVQ CX, R8
	ANDQ $-32, R8
	JE q512_tail
q512_loop2:
	VMOVUPS 0(AX), Z3
	VMOVUPS 64(AX), Z4
	VDIVPS Z0, Z3, Z3
	VDIVPS Z0, Z4, Z4
	VCVTPS2DQ Z3, Z3
	VCVTPS2DQ Z4, Z4
	VPADDD Z1, Z3, Z3
	VPADDD Z1, Z4, Z4
	VPMAXSD Z2, Z3, Z3
	VPMAXSD Z2, Z4, Z4
	VPMOVUSDB Z3, 0(DX)
	VPMOVUSDB Z4, 16(DX)
	ADDQ $128, AX
	ADDQ $32, DX
	SUBQ $32, R8
	JNE q512_loop2
q512_tail:
	ANDQ $16, CX
	JE q512_done
	VMOVUPS (AX), Z3
	VDIVPS Z0, Z3, Z3
	VCVTPS2DQ Z3, Z3
	VPADDD Z1, Z3, Z3
	VPMAXSD Z2, Z3, Z3
	VPMOVUSDB Z3, (DX)
q512_done:
	VZEROUPPER
	RET

// EXP512_CONSTS loads constants into Z16..Z26.
// Z16=expLo, Z17=expHi, Z18=log2e, Z19=ln2Hi, Z20=ln2Lo,
// Z21=c6, Z22=c5, Z23=c4, Z24=c3, Z25=c2, Z26=1.0
#define LOAD_EXP512_CONSTS \
	VBROADCASTSS ·c512+0(SB), Z16; \
	VBROADCASTSS ·c512+4(SB), Z17; \
	VBROADCASTSS ·c512+8(SB), Z18; \
	VBROADCASTSS ·c512+12(SB), Z19; \
	VBROADCASTSS ·c512+16(SB), Z20; \
	VBROADCASTSS ·c512+20(SB), Z21; \
	VBROADCASTSS ·c512+24(SB), Z22; \
	VBROADCASTSS ·c512+28(SB), Z23; \
	VBROADCASTSS ·c512+32(SB), Z24; \
	VBROADCASTSS ·c512+36(SB), Z25; \
	VBROADCASTSS ·c512+40(SB), Z26

// EXP512(x, k, p): computes exp(x) -> p using Z16..Z26. Clobbers x, k, p.
// Operand order keeps x as src2 so NaN inputs propagate through VMAXPS/VMINPS.
#define EXP512(x, k, p) \
	VMAXPS x, Z16, x; \
	VMINPS x, Z17, x; \
	VMULPS Z18, x, k; \
	VRNDSCALEPS $0, k, k; \
	VFNMADD231PS Z19, k, x; \
	VFNMADD231PS Z20, k, x; \
	VMOVAPS Z21, p; \
	VFMADD213PS Z22, x, p; \
	VFMADD213PS Z23, x, p; \
	VFMADD213PS Z24, x, p; \
	VFMADD213PS Z25, x, p; \
	VFMADD213PS Z26, x, p; \
	VFMADD213PS Z26, x, p; \
	VSCALEFPS k, p, p

// GELU512(x, out): computes exact-erf GeLU(x) -> out.
// Clamps t = |x|/sqrt(2) <= 16.0 (keeping t as src2 so NaN propagates while
// +Inf yields erfc=0 -> +Inf cleanly instead of Inf*0=NaN).
#define GELU512(x, out) \
	VPANDD Z28, x, Z1; \
	VMULPS Z27, Z1, Z1; \
	VBROADCASTSS ·c512+88(SB), Z2; \
	VMINPS Z1, Z2, Z1; \
	VMOVAPS Z26, Z2; \
	VFMADD231PS Z30, Z1, Z2; \
	VRCP14PS Z2, Z3; \
	VMOVAPS Z31, Z4; \
	VFNMADD231PS Z2, Z3, Z4; \
	VMULPS Z4, Z3, Z3; \
	VBROADCASTSS ·c512+80(SB), Z4; \
	VBROADCASTSS ·c512+76(SB), Z5; \
	VFMADD213PS Z5, Z3, Z4; \
	VBROADCASTSS ·c512+72(SB), Z5; \
	VFMADD213PS Z5, Z3, Z4; \
	VBROADCASTSS ·c512+68(SB), Z5; \
	VFMADD213PS Z5, Z3, Z4; \
	VBROADCASTSS ·c512+64(SB), Z5; \
	VFMADD213PS Z5, Z3, Z4; \
	VMULPS Z3, Z4, Z4; \
	VMULPS Z1, Z1, Z1; \
	VPXORD Z29, Z1, Z1; \
	EXP512(Z1, Z2, Z3); \
	VMULPS Z3, Z4, Z4; \
	VSUBPS Z4, Z26, Z4; \
	VPANDD Z29, x, Z5; \
	VPXORD Z5, Z4, Z4; \
	VADDPS Z26, Z4, Z4; \
	VMULPS Z25, x, Z5; \
	VMULPS Z4, Z5, out

#define LOAD_GELU512_CONSTS \
	LOAD_EXP512_CONSTS; \
	VBROADCASTSS ·c512+48(SB), Z27; \
	VPBROADCASTD ·c512+52(SB), Z28; \
	VPBROADCASTD ·c512+56(SB), Z29; \
	VBROADCASTSS ·c512+60(SB), Z30; \
	VBROADCASTSS ·c512+44(SB), Z31

// Horizontal reductions of Z -> X (caller passes matching Z/Y/X names + Y/X scratch).
#define HSUM512(z, y, x, tmpY, tmpX) \
	VEXTRACTF64X4 $1, z, tmpY; \
	VADDPS tmpY, y, y; \
	VEXTRACTF128 $1, y, tmpX; \
	VADDPS tmpX, x, x; \
	VMOVSHDUP x, tmpX; \
	VADDPS tmpX, x, x; \
	VMOVHLPS x, x, tmpX; \
	VADDSS tmpX, x, x

// Horizontal sum of 8 float64 lanes in z (Z0..Z15) -> low float64 in x.
#define HSUM512_F64(z, y, x, tmpY, tmpX) \
	VEXTRACTF64X4 $1, z, tmpY; \
	VADDPD tmpY, y, y; \
	VEXTRACTF128 $1, y, tmpX; \
	VADDPD tmpX, x, x; \
	VUNPCKHPD x, x, tmpX; \
	VADDSD tmpX, x, x

#define HMAX512(z, y, x, tmpY, tmpX) \
	VEXTRACTF64X4 $1, z, tmpY; \
	VMAXPS tmpY, y, y; \
	VEXTRACTF128 $1, y, tmpX; \
	VMAXPS tmpX, x, x; \
	VMOVSHDUP x, tmpX; \
	VMAXPS tmpX, x, x; \
	VMOVHLPS x, x, tmpX; \
	VMAXSS tmpX, x, x

#define HMIN512(z, y, x, tmpY, tmpX) \
	VEXTRACTF64X4 $1, z, tmpY; \
	VMINPS tmpY, y, y; \
	VEXTRACTF128 $1, y, tmpX; \
	VMINPS tmpX, x, x; \
	VMOVSHDUP x, tmpX; \
	VMINPS tmpX, x, x; \
	VMOVHLPS x, x, tmpX; \
	VMINSS tmpX, x, x

TEXT ·gelu512(SB),NOSPLIT,$0-16
	MOVQ x+0(FP), AX
	MOVQ n+8(FP), CX
	LOAD_GELU512_CONSTS
gelu512_loop:
	VMOVUPS (AX), Z0
	GELU512(Z0, Z0)
	VMOVUPS Z0, (AX)
	ADDQ $64, AX
	SUBQ $16, CX
	JNE gelu512_loop
	VZEROUPPER
	RET

TEXT ·gegluRow512(SB),NOSPLIT,$0-24
	MOVQ dst+0(FP), DX
	MOVQ src+8(FP), AX
	MOVQ intermediate+16(FP), CX
	LEAQ (AX)(CX*4), BX // up half pointer
	LOAD_GELU512_CONSTS
geglu512_loop:
	VMOVUPS (AX), Z0
	GELU512(Z0, Z0)
	VMULPS (BX), Z0, Z0
	VMOVUPS Z0, (DX)
	ADDQ $64, AX
	ADDQ $64, BX
	ADDQ $64, DX
	SUBQ $16, CX
	JNE geglu512_loop
	VZEROUPPER
	RET

TEXT ·gegluRange512(SB),NOSPLIT,$0-48
	MOVQ dst+0(FP), DX
	MOVQ src+8(FP), AX
	MOVQ rows+16(FP), R8
	MOVQ intermediate+24(FP), R9
	MOVQ loOut+32(FP), R10
	MOVQ hiOut+40(FP), R11
	LOAD_GELU512_CONSTS
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	KXORW K1, K1, K1
geglur512_row:
	LEAQ (AX)(R9*4), BX // up half
	MOVQ R9, CX
geglur512_loop:
	VMOVUPS (AX), Z0
	GELU512(Z0, Z0)
	VMULPS (BX), Z0, Z0
	VMOVUPS Z0, (DX)
	VMINPS Z0, Z14, Z14
	VMAXPS Z0, Z15, Z15
	VCMPPS $3, Z0, Z0, K2
	KORW K2, K1, K1
	ADDQ $64, AX
	ADDQ $64, BX
	ADDQ $64, DX
	SUBQ $16, CX
	JNE geglur512_loop
	LEAQ (AX)(R9*4), AX // skip up half to next row
	DECQ R8
	JNE geglur512_row
	HMIN512(Z14, Y14, X14, Y1, X1)
	HMAX512(Z15, Y15, X15, Y1, X1)
	VMOVSS X14, (R10)
	VMOVSS X15, (R11)
	KMOVW K1, R8
	TESTL R8, R8
	JE geglur512_done
	MOVL $0x7fc00000, (R10)
	MOVL $0x7fc00000, (R11)
geglur512_done:
	VZEROUPPER
	RET

TEXT ·softmax512(SB),NOSPLIT,$0-16
	MOVQ x+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ CX, R8
	ANDQ $15, R8          // tail count 0..15
	MOVQ CX, R9
	SUBQ R8, R9           // main count (multiple of 16, >= 16)
	XORQ R10, R10
	TESTQ R8, R8
	JE sm512_nomask
	MOVQ $1, R10
	MOVQ R8, CX
	SHLQ CL, R10
	DECQ R10
	KMOVW R10, K1
sm512_nomask:
	// Pass 1: find max
	VMOVUPS (AX), Z0
	MOVQ AX, SI
	ADDQ $64, SI
	MOVQ R9, CX
	SUBQ $16, CX
	JE sm512_max_tail
sm512_max_loop:
	VMAXPS (SI), Z0, Z0
	ADDQ $64, SI
	SUBQ $16, CX
	JNE sm512_max_loop
sm512_max_tail:
	TESTQ R8, R8
	JE sm512_max_reduce
	VMOVAPS Z0, Z1
	VMOVUPS (SI), K1, Z1
	VMAXPS Z1, Z0, Z0
sm512_max_reduce:
	HMAX512(Z0, Y0, X0, Y1, X1)
	VBROADCASTSS X0, Z15 // peak

	// Pass 2: exp(x - peak) and sum
	LOAD_EXP512_CONSTS
	VPXORD Z14, Z14, Z14
	MOVQ AX, SI
	MOVQ R9, CX
sm512_exp_loop:
	VMOVUPS (SI), Z0
	VSUBPS Z15, Z0, Z0
	EXP512(Z0, Z1, Z2)
	VMOVUPS Z2, (SI)
	VADDPS Z2, Z14, Z14
	ADDQ $64, SI
	SUBQ $16, CX
	JNE sm512_exp_loop
	TESTQ R8, R8
	JE sm512_sum_reduce
	VMOVUPS.Z (SI), K1, Z0
	VSUBPS Z15, Z0, Z0
	EXP512(Z0, Z1, Z2)
	VMOVUPS Z2, K1, (SI)
	VADDPS Z2, Z14, K1, Z14
sm512_sum_reduce:
	HSUM512(Z14, Y14, X14, Y1, X1)
	VMOVSS ·c512+40(SB), X0
	VDIVSS X14, X0, X0
	VBROADCASTSS X0, Z15 // invSum

	// Pass 3: scale
	MOVQ AX, SI
	MOVQ R9, CX
sm512_scale_loop:
	VMOVUPS (SI), Z0
	VMULPS Z15, Z0, Z0
	VMOVUPS Z0, (SI)
	ADDQ $64, SI
	SUBQ $16, CX
	JNE sm512_scale_loop
	TESTQ R8, R8
	JE sm512_done
	VMOVUPS.Z (SI), K1, Z0
	VMULPS Z15, Z0, Z0
	VMOVUPS Z0, K1, (SI)
sm512_done:
	VZEROUPPER
	RET

TEXT ·layerNorm512(SB),NOSPLIT,$0-64
	MOVQ dst+0(FP), DX
	MOVQ src+8(FP), AX
	MOVQ gain+16(FP), BX
	MOVQ bias+24(FP), R10
	MOVQ rows+32(FP), R8
	MOVQ width+40(FP), R9
	MOVQ loOut+48(FP), R11
	MOVQ hiOut+56(FP), R12

	CVTSQ2SD R9, X10
	VMOVSD ·c512f64+0(SB), X11 // 1.0 (float64)
	VDIVSD X10, X11, X10       // invWidth = 1.0 / float64(width)
	VMOVSD ·c512f64+8(SB), X12 // eps = 1e-5 (float64)
	VPXORD Z14, Z14, Z14       // global lo
	VPXORD Z15, Z15, Z15       // global hi
	KXORW K1, K1, K1           // sticky NaN mask across range outputs

ln512_row:
	// Pass 1: mean in float64 (two 8-lane accumulators hide VADDPD latency).
	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	MOVQ AX, SI
	MOVQ R9, CX
ln512_mean:
	VCVTPS2PD 0(SI), Z2
	VCVTPS2PD 32(SI), Z3
	VADDPD Z2, Z0, Z0
	VADDPD Z3, Z1, Z1
	ADDQ $64, SI
	SUBQ $16, CX
	JNE ln512_mean

	VADDPD Z1, Z0, Z0
	HSUM512_F64(Z0, Y0, X0, Y3, X3)
	VMULSD X10, X0, X0   // mean64
	VBROADCASTSD X0, Z6  // [mean64 x 8] (AVX512F)

	// Pass 2: centered variance sum((x - mean64)^2) in float64.
	VPXORD Z1, Z1, Z1
	VPXORD Z7, Z7, Z7
	MOVQ AX, SI
	MOVQ R9, CX
ln512_var:
	VCVTPS2PD 0(SI), Z2
	VCVTPS2PD 32(SI), Z3
	VSUBPD Z6, Z2, Z2
	VSUBPD Z6, Z3, Z3
	VFMADD231PD Z2, Z2, Z1
	VFMADD231PD Z3, Z3, Z7
	ADDQ $64, SI
	SUBQ $16, CX
	JNE ln512_var

	VADDPD Z7, Z1, Z1
	HSUM512_F64(Z1, Y1, X1, Y3, X3)
	VMULSD X10, X1, X1     // var64 = sq * invWidth
	VADDSD X12, X1, X1     // var64 + 1e-5
	VSQRTSD X1, X1, X1     // sqrt(var64 + 1e-5)
	VDIVSD X1, X11, X1     // invStd64
	VCVTSD2SS X0, X0, X0   // mean32
	VCVTSD2SS X1, X1, X1   // invStd32
	VBROADCASTSS X0, Z4    // mean32
	VBROADCASTSS X1, Z5    // invStd32

	MOVQ AX, SI
	MOVQ DX, DI
	MOVQ BX, R13
	MOVQ R10, R14
	MOVQ R9, CX
	TESTQ R10, R10
	JNE ln512_norm_bias
	TESTQ R11, R11
	JNE ln512_norm_range
ln512_norm:
	VMOVUPS (SI), Z2
	VSUBPS Z4, Z2, Z2
	VMULPS Z5, Z2, Z2
	VMULPS (R13), Z2, Z2
	VMOVUPS Z2, (DI)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $64, R13
	SUBQ $16, CX
	JNE ln512_norm
	JMP ln512_next

ln512_norm_range:
	VMOVUPS (SI), Z2
	VSUBPS Z4, Z2, Z2
	VMULPS Z5, Z2, Z2
	VMULPS (R13), Z2, Z2
	VMOVUPS Z2, (DI)
	VMINPS Z2, Z14, Z14
	VMAXPS Z2, Z15, Z15
	VCMPPS $3, Z2, Z2, K2
	KORW K2, K1, K1
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $64, R13
	SUBQ $16, CX
	JNE ln512_norm_range
	JMP ln512_next

ln512_norm_bias:
	VMOVUPS (SI), Z2
	VSUBPS Z4, Z2, Z2
	VMULPS Z5, Z2, Z2
	VMULPS (R13), Z2, Z2
	VADDPS (R14), Z2, Z2
	VMOVUPS Z2, (DI)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $64, R13
	ADDQ $64, R14
	SUBQ $16, CX
	JNE ln512_norm_bias

ln512_next:
	LEAQ (AX)(R9*4), AX
	LEAQ (DX)(R9*4), DX
	DECQ R8
	JNE ln512_row

	TESTQ R11, R11
	JE ln512_done
	HMIN512(Z14, Y14, X14, Y3, X3)
	HMAX512(Z15, Y15, X15, Y3, X3)
	VMOVSS X14, (R11)
	VMOVSS X15, (R12)
	KMOVW K1, R8
	TESTL R8, R8
	JE ln512_done
	MOVL $0x7fc00000, (R11)
	MOVL $0x7fc00000, (R12)
ln512_done:
	VZEROUPPER
	RET

// addLayerNorm512 fuses x += delta with 2-pass FP64 LayerNorm(dst, x, gain) and [lo, hi] tracking.
TEXT ·addLayerNorm512(SB),NOSPLIT,$0-64
	MOVQ x+0(FP), AX
	MOVQ delta+8(FP), R10
	MOVQ dst+16(FP), DX
	MOVQ gain+24(FP), BX
	MOVQ rows+32(FP), R8
	MOVQ width+40(FP), R9
	MOVQ loOut+48(FP), R11
	MOVQ hiOut+56(FP), R12

	CVTSQ2SD R9, X10
	VMOVSD ·c512f64+0(SB), X11
	VDIVSD X10, X11, X10
	VMOVSD ·c512f64+8(SB), X12
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	KXORW K1, K1, K1

aln512_row:
	// Pass 1: x += delta and mean in float64.
	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	MOVQ AX, SI
	MOVQ R10, DI
	MOVQ R9, CX
aln512_mean:
	VMOVUPS (SI), Z2
	VADDPS (DI), Z2, Z2
	VMOVUPS Z2, (SI)
	VCVTPS2PD Y2, Z3
	VADDPD Z3, Z0, Z0
	VEXTRACTF64X4 $1, Z2, Y2
	VCVTPS2PD Y2, Z3
	VADDPD Z3, Z1, Z1
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $16, CX
	JNE aln512_mean

	VADDPD Z1, Z0, Z0
	HSUM512_F64(Z0, Y0, X0, Y3, X3)
	VMULSD X10, X0, X0
	VBROADCASTSD X0, Z6

	// Pass 2: centered variance sum((x - mean64)^2) in float64 from L1-hot x.
	VPXORD Z1, Z1, Z1
	VPXORD Z7, Z7, Z7
	MOVQ AX, SI
	MOVQ R9, CX
aln512_var:
	VCVTPS2PD 0(SI), Z2
	VCVTPS2PD 32(SI), Z3
	VSUBPD Z6, Z2, Z2
	VSUBPD Z6, Z3, Z3
	VFMADD231PD Z2, Z2, Z1
	VFMADD231PD Z3, Z3, Z7
	ADDQ $64, SI
	SUBQ $16, CX
	JNE aln512_var

	VADDPD Z7, Z1, Z1
	HSUM512_F64(Z1, Y1, X1, Y3, X3)
	VMULSD X10, X1, X1
	VADDSD X12, X1, X1
	VSQRTSD X1, X1, X1
	VDIVSD X1, X11, X1
	VCVTSD2SS X0, X0, X0
	VCVTSD2SS X1, X1, X1
	VBROADCASTSS X0, Z4
	VBROADCASTSS X1, Z5

	MOVQ AX, SI
	MOVQ DX, DI
	MOVQ BX, R13
	MOVQ R9, CX
aln512_norm:
	VMOVUPS (SI), Z2
	VSUBPS Z4, Z2, Z2
	VMULPS Z5, Z2, Z2
	VMULPS (R13), Z2, Z2
	VMOVUPS Z2, (DI)
	VMINPS Z2, Z14, Z14
	VMAXPS Z2, Z15, Z15
	VCMPPS $3, Z2, Z2, K2
	KORW K2, K1, K1
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $64, R13
	SUBQ $16, CX
	JNE aln512_norm

	LEAQ (AX)(R9*4), AX
	LEAQ (R10)(R9*4), R10
	LEAQ (DX)(R9*4), DX
	DECQ R8
	JNE aln512_row

	HMIN512(Z14, Y14, X14, Y3, X3)
	HMAX512(Z15, Y15, X15, Y3, X3)
	VMOVSS X14, (R11)
	VMOVSS X15, (R12)
	KMOVW K1, R8
	TESTL R8, R8
	JE aln512_done
	MOVL $0x7fc00000, (R11)
	MOVL $0x7fc00000, (R12)
aln512_done:
	VZEROUPPER
	RET

TEXT ·add512(SB),NOSPLIT,$0-24
	MOVQ dst+0(FP), DX
	MOVQ src+8(FP), AX
	MOVQ n+16(FP), CX
add512_loop:
	VMOVUPS (DX), Z0
	VADDPS (AX), Z0, Z0
	VMOVUPS Z0, (DX)
	ADDQ $64, AX
	ADDQ $64, DX
	SUBQ $16, CX
	JNE add512_loop
	VZEROUPPER
	RET

TEXT ·addScaled512(SB),NOSPLIT,$0-28
	MOVQ dst+0(FP), DX
	MOVQ src+8(FP), AX
	MOVQ n+16(FP), CX
	VBROADCASTSS scale+24(FP), Z1
addsc512_loop:
	VMOVUPS (DX), Z0
	VFMADD231PS (AX), Z1, Z0
	VMOVUPS Z0, (DX)
	ADDQ $64, AX
	ADDQ $64, DX
	SUBQ $16, CX
	JNE addsc512_loop
	VZEROUPPER
	RET

TEXT ·rope512(SB),NOSPLIT,$0-24
	MOVQ dst+0(FP), DX
	MOVQ src+8(FP), AX
	MOVQ rot+16(FP), BX
	VMOVUPS 0(AX), Z0
	VMOVUPS 64(AX), Z1
	VMOVUPS 128(AX), Z2
	VMOVUPS 192(AX), Z3
	VMOVUPS 0(BX), Z4
	VMOVUPS 64(BX), Z5
	VMOVUPS 128(BX), Z6
	VMOVUPS 192(BX), Z7
	VMULPS Z4, Z0, Z8
	VFNMADD231PS Z6, Z2, Z8
	VMULPS Z5, Z1, Z9
	VFNMADD231PS Z7, Z3, Z9
	VMULPS Z4, Z2, Z10
	VFMADD231PS Z6, Z0, Z10
	VMULPS Z5, Z3, Z11
	VFMADD231PS Z7, Z1, Z11
	VMOVUPS Z8, 0(DX)
	VMOVUPS Z9, 64(DX)
	VMOVUPS Z10, 128(DX)
	VMOVUPS Z11, 192(DX)
	VZEROUPPER
	RET

TEXT ·scoreTile(SB),NOSPLIT,$0-40
	MOVQ dst+0(FP), DX
	MOVQ query+8(FP), AX
	MOVQ keys+16(FP), BX
	MOVQ stride+24(FP), SI
	MOVQ mask+32(FP), DI
	LOAD_MASK(DI)
	MOVQ $64, CX
	ZERO(Z0, Z1, Z2, Z3)
scores512:
	VBROADCASTSS (AX), Z4
	VFMADD231PS 0(BX), Z4, K1, Z0
	VFMADD231PS 64(BX), Z4, K2, Z1
	VFMADD231PS 128(BX), Z4, K3, Z2
	VFMADD231PS 192(BX), Z4, K4, Z3
	ADDQ $4, AX
	LEAQ (BX)(SI*4), BX
	DECQ CX
	JNE scores512
	STORE_MASKED(DX, Z0, Z1, Z2, Z3)
	VZEROUPPER
	RET

TEXT ·poolTile(SB),NOSPLIT,$0-32
	MOVQ dst+0(FP), DX
	MOVQ scores+8(FP), AX
	MOVQ values+16(FP), BX
	MOVQ n+24(FP), CX
	ZERO(Z0, Z1, Z2, Z3)
pool512:
	VBROADCASTSS (AX), Z4
	VFMADD231PS 0(BX), Z4, Z0
	VFMADD231PS 64(BX), Z4, Z1
	VFMADD231PS 128(BX), Z4, Z2
	VFMADD231PS 192(BX), Z4, Z3
	ADDQ $4, AX
	ADDQ $256, BX
	DECQ CX
	JNE pool512
	VMOVUPS Z0, 0(DX)
	VMOVUPS Z1, 64(DX)
	VMOVUPS Z2, 128(DX)
	VMOVUPS Z3, 192(DX)
	VZEROUPPER
	RET
