//go:build arm64 && !purego

#include "textflag.h"

DATA ·carm+0(SB)/4, $0xc2aeac50  // -87.33654
DATA ·carm+4(SB)/4, $0x42b0c0a5  // +88.37626
DATA ·carm+8(SB)/4, $0x3fb8aa3b  // log2(e)
DATA ·carm+12(SB)/4, $0x3f317200 // ln2_hi
DATA ·carm+16(SB)/4, $0x35bfbe8e // ln2_lo
DATA ·carm+20(SB)/4, $0x3ab60b61 // c6 = 1/720
DATA ·carm+24(SB)/4, $0x3c088889 // c5 = 1/120
DATA ·carm+28(SB)/4, $0x3d2aaaab // c4 = 1/24
DATA ·carm+32(SB)/4, $0x3e2aaaab // c3 = 1/6
DATA ·carm+36(SB)/4, $0x3f000000 // c2 = 0.5 (also half)
DATA ·carm+40(SB)/4, $0x3f800000 // 1.0
DATA ·carm+44(SB)/4, $0x3f3504f3 // 1/sqrt(2)
DATA ·carm+48(SB)/4, $0x80000000 // sign mask
DATA ·carm+52(SB)/4, $0x3ea7ba05 // A&S p
DATA ·carm+56(SB)/4, $0x3e827906 // a1
DATA ·carm+60(SB)/4, $0xbe91a98e // a2
DATA ·carm+64(SB)/4, $0x3fb5f0e3 // a3
DATA ·carm+68(SB)/4, $0xbfba00e3 // a4
DATA ·carm+72(SB)/4, $0x3f87dc22 // a5
DATA ·carm+76(SB)/4, $0x00000000 // reserved
DATA ·carm+80(SB)/4, $0x0000007f // int32(127)
DATA ·carm+84(SB)/4, $0x000000ff // int32(255)
GLOBL ·carm(SB), RODATA|NOPTR, $88

// Shared float64 constants for 2-pass centered LayerNorm statistics.
DATA ·carmf64+0(SB)/8, $0x3ff0000000000000 // 1.0 (float64)
DATA ·carmf64+8(SB)/8, $0x3ee4f8b588e368f1 // eps = 1e-5 (float64)
GLOBL ·carmf64(SB), RODATA|NOPTR, $16

// ARMv8.2+ SDOT Vd.4S, Vn.16B, Vm.16B
#define SDOT_VEC(rd, rn, rm) WORD $(0x4e809400 | ((rm)<<16) | ((rn)<<5) | (rd))
// ARMv8.6+ FEAT_I8MM USDOT Vd.4S, Vn.16B(u8), Vm.16B(s8)
#define USDOT_VEC(rd, rn, rm) WORD $(0x4e809c00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define SCVTF_4S(rd, rn) WORD $(0x4e21d800 | ((rn)<<5) | (rd))
#define DUP_4S_W(rd, rn) WORD $(0x4e040c00 | ((rn)<<5) | (rd))
#define LD1R_4S(rt, rn) WORD $(0x4d40c800 | ((rn)<<5) | (rt))
#define MUL_4S(rd, rn, rm) WORD $(0x4ea09c00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FADD_4S(rd, rn, rm) WORD $(0x4e20d400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FSUB_4S(rd, rn, rm) WORD $(0x4ea0d400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMUL_4S(rd, rn, rm) WORD $(0x6e20dc00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMLA_4S(rd, rn, rm) WORD $(0x4e20cc00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMLS_4S(rd, rn, rm) WORD $(0x4ea0cc00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMAX_4S(rd, rn, rm) WORD $(0x4e20f400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMIN_4S(rd, rn, rm) WORD $(0x4ea0f400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FCMGT_4S(rd, rn, rm) WORD $(0x6ea0e400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define BIC_16B(rd, rn, rm) WORD $(0x4e601c00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FRINTN_4S(rd, rn) WORD $(0x4e218800 | ((rn)<<5) | (rd))
#define FCVTNS_4S(rd, rn) WORD $(0x4e21a800 | ((rn)<<5) | (rd))
#define FRECPE_4S(rd, rn) WORD $(0x4ea1d800 | ((rn)<<5) | (rd))
#define FRECPS_4S(rd, rn, rm) WORD $(0x4e20fc00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define SHL23_4S(rd, rn) WORD $(0x4f375400 | ((rn)<<5) | (rd))
#define FABS_4S(rd, rn) WORD $(0x4ea0f800 | ((rn)<<5) | (rd))
#define FNEG_4S(rd, rn) WORD $(0x6ea0f800 | ((rn)<<5) | (rd))
#define FDIV_4S(rd, rn, rm) WORD $(0x6e20fc00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define AND_16B(rd, rn, rm) WORD $(0x4e201c00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define SMAX_4S(rd, rn, rm) WORD $(0x4ea06400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define SMIN_4S(rd, rn, rm) WORD $(0x4ea06c00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FADDP_4S(rd, rn, rm) WORD $(0x6e20d400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMAXV_4S(rd, rn) WORD $(0x6e30f800 | ((rn)<<5) | (rd))
#define FMINV_4S(rd, rn) WORD $(0x6eb0f800 | ((rn)<<5) | (rd))
#define UQXTN_4H(rd, rn) WORD $(0x2e614800 | ((rn)<<5) | (rd))
#define UQXTN_8B(rd, rn) WORD $(0x2e214800 | ((rn)<<5) | (rd))
#define FCVTL_2D(rd, rn) WORD $(0x0e617800 | ((rn)<<5) | (rd))
#define FCVTL2_2D(rd, rn) WORD $(0x4e617800 | ((rn)<<5) | (rd))
#define FADD_2D(rd, rn, rm) WORD $(0x4e60d400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FSUB_2D(rd, rn, rm) WORD $(0x4ee0d400 | ((rm)<<16) | ((rn)<<5) | (rd))
#define FMLA_2D(rd, rn, rm) WORD $(0x4e60cc00 | ((rm)<<16) | ((rn)<<5) | (rd))
#define DUP_2D_D0(rd, rn) WORD $(0x4e080400 | ((rn)<<5) | (rd))
#define FADDP_D(rd, rn) WORD $(0x7e70d800 | ((rn)<<5) | (rd))

#define ARM_ROWS6 \
	ADD R6, R0, R1; \
	CMP $2, R7; \
	CSEL LO, R0, R1, R1; \
	ADD R6, R1, R2; \
	CMP $3, R7; \
	CSEL LO, R1, R2, R2; \
	ADD R6, R2, R3; \
	CMP $4, R7; \
	CSEL LO, R2, R3, R3; \
	ADD R6, R3, R4; \
	CMP $5, R7; \
	CSEL LO, R3, R4, R4; \
	ADD R6, R4, R5; \
	CMP $6, R7; \
	CSEL LO, R4, R5, R5

#define ZERO4(a, b, c, d) \
	VEOR a.B16, a.B16, a.B16; \
	VEOR b.B16, b.B16, b.B16; \
	VEOR c.B16, c.B16, c.B16; \
	VEOR d.B16, d.B16, d.B16

#define ZERO_ALL24 \
	ZERO4(V0, V1, V2, V3); \
	ZERO4(V4, V5, V6, V7); \
	ZERO4(V8, V9, V10, V11); \
	ZERO4(V12, V13, V14, V15); \
	ZERO4(V16, V17, V18, V19); \
	ZERO4(V20, V21, V22, V23)

#define STORE4(reg, a, b, c, d) \
	VST1 [a.S4, b.S4, c.S4, d.S4], (reg)

#define DOT_ROW(op, reg, regNum, a, b, c, d) \
	LD1R_4S(28, regNum); \
	ADD $4, reg, reg; \
	op(a, 28, 24); \
	op(b, 28, 25); \
	op(c, 28, 26); \
	op(d, 28, 27)

#define ADD_CVT4(a, b, c, d, ai, bi, ci, di) \
	VADD V24.S4, a.S4, a.S4; \
	VADD V25.S4, b.S4, b.S4; \
	VADD V26.S4, c.S4, c.S4; \
	VADD V27.S4, d.S4, d.S4; \
	SCVTF_4S(ai, ai); \
	SCVTF_4S(bi, bi); \
	SCVTF_4S(ci, ci); \
	SCVTF_4S(di, di)

#define MUL_SCALE4(ai, bi, ci, di) \
	FMUL_4S(ai, ai, 28); \
	FMUL_4S(bi, bi, 29); \
	FMUL_4S(ci, ci, 30); \
	FMUL_4S(di, di, 31)

#define FINISH_INT_ARM64 \
	MOVD sums+48(FP), R8; \
	MOVD scales+56(FP), R9; \
	MOVW negZero+64(FP), R10; \
	MOVW xScale+68(FP), R11; \
	DUP_4S_W(28, 10); \
	VLD1 (R8), [V24.S4, V25.S4, V26.S4, V27.S4]; \
	MUL_4S(24, 24, 28); \
	MUL_4S(25, 25, 28); \
	MUL_4S(26, 26, 28); \
	MUL_4S(27, 27, 28); \
	ADD_CVT4(V0, V1, V2, V3, 0, 1, 2, 3); \
	ADD_CVT4(V4, V5, V6, V7, 4, 5, 6, 7); \
	ADD_CVT4(V8, V9, V10, V11, 8, 9, 10, 11); \
	ADD_CVT4(V12, V13, V14, V15, 12, 13, 14, 15); \
	ADD_CVT4(V16, V17, V18, V19, 16, 17, 18, 19); \
	ADD_CVT4(V20, V21, V22, V23, 20, 21, 22, 23); \
	DUP_4S_W(24, 11); \
	VLD1 (R9), [V28.S4, V29.S4, V30.S4, V31.S4]; \
	FMUL_4S(28, 28, 24); \
	FMUL_4S(29, 29, 24); \
	FMUL_4S(30, 30, 24); \
	FMUL_4S(31, 31, 24); \
	MUL_SCALE4(0, 1, 2, 3); \
	MUL_SCALE4(4, 5, 6, 7); \
	MUL_SCALE4(8, 9, 10, 11); \
	MUL_SCALE4(12, 13, 14, 15); \
	MUL_SCALE4(16, 17, 18, 19); \
	MUL_SCALE4(20, 21, 22, 23); \
	MOVD dst+0(FP), R0; \
	MOVD stride+32(FP), R6; \
	LSL $2, R6, R6; \
	ARM_ROWS6; \
	STORE4(R0, V0, V1, V2, V3); \
	STORE4(R1, V4, V5, V6, V7); \
	STORE4(R2, V8, V9, V10, V11); \
	STORE4(R3, V12, V13, V14, V15); \
	STORE4(R4, V16, V17, V18, V19); \
	STORE4(R5, V20, V21, V22, V23); \
	RET

TEXT ·intTileUSDOT(SB),NOSPLIT,$0-72
	MOVD x+8(FP), R0
	MOVD w+16(FP), R8
	MOVD groups+24(FP), R9
	MOVD rows+40(FP), R7
	LSL $2, R9, R6
	ARM_ROWS6
	ZERO_ALL24
usdot_loop:
	VLD1.P 64(R8), [V24.B16, V25.B16, V26.B16, V27.B16]
	DOT_ROW(USDOT_VEC, R0, 0, 0, 1, 2, 3)
	DOT_ROW(USDOT_VEC, R1, 1, 4, 5, 6, 7)
	DOT_ROW(USDOT_VEC, R2, 2, 8, 9, 10, 11)
	DOT_ROW(USDOT_VEC, R3, 3, 12, 13, 14, 15)
	DOT_ROW(USDOT_VEC, R4, 4, 16, 17, 18, 19)
	DOT_ROW(USDOT_VEC, R5, 5, 20, 21, 22, 23)
	SUBS $1, R9, R9
	BNE usdot_loop
	FINISH_INT_ARM64

TEXT ·intTileSDOT(SB),NOSPLIT,$0-72
	MOVD x+8(FP), R0
	MOVD w+16(FP), R8
	MOVD groups+24(FP), R9
	MOVD rows+40(FP), R7
	LSL $2, R9, R6
	ARM_ROWS6
	ZERO_ALL24
sdot_loop:
	VLD1.P 64(R8), [V24.B16, V25.B16, V26.B16, V27.B16]
	DOT_ROW(SDOT_VEC, R0, 0, 0, 1, 2, 3)
	DOT_ROW(SDOT_VEC, R1, 1, 4, 5, 6, 7)
	DOT_ROW(SDOT_VEC, R2, 2, 8, 9, 10, 11)
	DOT_ROW(SDOT_VEC, R3, 3, 12, 13, 14, 15)
	DOT_ROW(SDOT_VEC, R4, 4, 16, 17, 18, 19)
	DOT_ROW(SDOT_VEC, R5, 5, 20, 21, 22, 23)
	SUBS $1, R9, R9
	BNE sdot_loop
	FINISH_INT_ARM64

#define FLT_ROW_ARM64(reg, regNum, a, b, c, d) \
	LD1R_4S(28, regNum); \
	ADD $4, reg, reg; \
	FMLA_4S(a, 24, 28); \
	FMLA_4S(b, 25, 28); \
	FMLA_4S(c, 26, 28); \
	FMLA_4S(d, 27, 28)

TEXT ·floatTileNEON(SB),NOSPLIT,$0-48
	MOVD x+8(FP), R0
	MOVD w+16(FP), R8
	MOVD groups+24(FP), R9
	MOVD rows+40(FP), R7
	LSL $2, R9, R6
	ARM_ROWS6
	ZERO_ALL24
flt_arm_loop:
	VLD1.P 64(R8), [V24.S4, V25.S4, V26.S4, V27.S4]
	FLT_ROW_ARM64(R0, 0, 0, 1, 2, 3)
	FLT_ROW_ARM64(R1, 1, 4, 5, 6, 7)
	FLT_ROW_ARM64(R2, 2, 8, 9, 10, 11)
	FLT_ROW_ARM64(R3, 3, 12, 13, 14, 15)
	FLT_ROW_ARM64(R4, 4, 16, 17, 18, 19)
	FLT_ROW_ARM64(R5, 5, 20, 21, 22, 23)
	SUBS $1, R9, R9
	BNE flt_arm_loop
	MOVD dst+0(FP), R0
	MOVD stride+32(FP), R6
	LSL $2, R6, R6
	ARM_ROWS6
	STORE4(R0, V0, V1, V2, V3)
	STORE4(R1, V4, V5, V6, V7)
	STORE4(R2, V8, V9, V10, V11)
	STORE4(R3, V12, V13, V14, V15)
	STORE4(R4, V16, V17, V18, V19)
	STORE4(R5, V20, V21, V22, V23)
	RET

TEXT ·floatAccumNEON(SB),NOSPLIT,$0-56
	MOVD dst+0(FP), R0
	MOVD dstStride+40(FP), R6
	MOVD rows+48(FP), R7
	LSL $2, R6, R6
	ARM_ROWS6
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1 (R2), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1 (R3), [V12.S4, V13.S4, V14.S4, V15.S4]
	VLD1 (R4), [V16.S4, V17.S4, V18.S4, V19.S4]
	VLD1 (R5), [V20.S4, V21.S4, V22.S4, V23.S4]

	MOVD x+8(FP), R0
	MOVD w+16(FP), R8
	MOVD xStride+32(FP), R6
	LSL $2, R6, R6
	ARM_ROWS6
	MOVD groups+24(FP), R9
	CBZ R9, fltacc_arm_done
fltacc_arm_loop:
	VLD1.P 64(R8), [V24.S4, V25.S4, V26.S4, V27.S4]
	FLT_ROW_ARM64(R0, 0, 0, 1, 2, 3)
	FLT_ROW_ARM64(R1, 1, 4, 5, 6, 7)
	FLT_ROW_ARM64(R2, 2, 8, 9, 10, 11)
	FLT_ROW_ARM64(R3, 3, 12, 13, 14, 15)
	FLT_ROW_ARM64(R4, 4, 16, 17, 18, 19)
	FLT_ROW_ARM64(R5, 5, 20, 21, 22, 23)
	SUBS $1, R9, R9
	BNE fltacc_arm_loop
fltacc_arm_done:
	MOVD dst+0(FP), R0
	MOVD dstStride+40(FP), R6
	LSL $2, R6, R6
	ARM_ROWS6
	STORE4(R0, V0, V1, V2, V3)
	STORE4(R1, V4, V5, V6, V7)
	STORE4(R2, V8, V9, V10, V11)
	STORE4(R3, V12, V13, V14, V15)
	STORE4(R4, V16, V17, V18, V19)
	STORE4(R5, V20, V21, V22, V23)
	RET

// Load NEON exp constants into V16..V27 using base register R12 = ·carm(SB).
#define LOAD_EXP_ARM \
	MOVD $·carm(SB), R12; \
	MOVW 0(R12), R13; DUP_4S_W(16, 13); \
	MOVW 4(R12), R13; DUP_4S_W(17, 13); \
	MOVW 8(R12), R13; DUP_4S_W(18, 13); \
	MOVW 12(R12), R13; DUP_4S_W(19, 13); \
	MOVW 16(R12), R13; DUP_4S_W(20, 13); \
	MOVW 20(R12), R13; DUP_4S_W(21, 13); \
	MOVW 24(R12), R13; DUP_4S_W(22, 13); \
	MOVW 28(R12), R13; DUP_4S_W(23, 13); \
	MOVW 32(R12), R13; DUP_4S_W(24, 13); \
	MOVW 36(R12), R13; DUP_4S_W(25, 13); \
	MOVW 40(R12), R13; DUP_4S_W(26, 13); \
	MOVW 80(R12), R13; DUP_4S_W(27, 13)

// EXP_ARM_V1_TO_V3 computes exp(V1) -> V3 using V16..V27.
// Uses FCMGT(lo, x) + BIC so x < lo zeroes cleanly while NaN propagates.
#define EXP_ARM_V1_TO_V3 \
	FCMGT_4S(4, 16, 1); \
	FMAX_4S(1, 1, 16); \
	FMIN_4S(1, 1, 17); \
	FMUL_4S(2, 1, 18); \
	FRINTN_4S(2, 2); \
	FMLS_4S(1, 2, 19); \
	FMLS_4S(1, 2, 20); \
	FCVTNS_4S(2, 2); \
	VADD V27.S4, V2.S4, V2.S4; \
	SHL23_4S(2, 2); \
	VMOV V22.B16, V3.B16; \
	FMLA_4S(3, 21, 1); \
	FMUL_4S(3, 3, 1); \
	FADD_4S(3, 3, 23); \
	FMUL_4S(3, 3, 1); \
	FADD_4S(3, 3, 24); \
	FMUL_4S(3, 3, 1); \
	FADD_4S(3, 3, 25); \
	FMUL_4S(3, 3, 1); \
	FADD_4S(3, 3, 26); \
	FMUL_4S(3, 3, 1); \
	FADD_4S(3, 3, 26); \
	FMUL_4S(3, 3, 2); \
	BIC_16B(3, 3, 4)

// GELU_ARM_V0: computes GeLU(V0) -> V0 using V16..V31 constants + V1..V7 scratch.
// V28=invSqrt2, V29=signMask, V30=erfP, V31=a5; a1..a4 loaded via R12.
#define LOAD_GELU_ARM \
	LOAD_EXP_ARM; \
	MOVW 44(R12), R13; DUP_4S_W(28, 13); \
	MOVW 48(R12), R13; DUP_4S_W(29, 13); \
	MOVW 52(R12), R13; DUP_4S_W(30, 13); \
	MOVW 72(R12), R13; DUP_4S_W(31, 13)

#define GELU_ARM_V0 \
	FABS_4S(1, 0); \
	FMUL_4S(1, 1, 28); \
	VMOV V26.B16, V2.B16; \
	FMLA_4S(2, 30, 1); \
	FRECPE_4S(3, 2); \
	FRECPS_4S(4, 2, 3); \
	FMUL_4S(3, 3, 4); \
	FRECPS_4S(4, 2, 3); \
	FMUL_4S(3, 3, 4); \
	VMOV V31.B16, V5.B16; \
	MOVW 68(R12), R13; DUP_4S_W(6, 13); \
	FMUL_4S(5, 5, 3); FADD_4S(5, 5, 6); \
	MOVW 64(R12), R13; DUP_4S_W(6, 13); \
	FMUL_4S(5, 5, 3); FADD_4S(5, 5, 6); \
	MOVW 60(R12), R13; DUP_4S_W(6, 13); \
	FMUL_4S(5, 5, 3); FADD_4S(5, 5, 6); \
	MOVW 56(R12), R13; DUP_4S_W(6, 13); \
	FMUL_4S(5, 5, 3); FADD_4S(5, 5, 6); \
	FMUL_4S(5, 5, 3); \
	FMUL_4S(1, 1, 1); \
	FNEG_4S(1, 1); \
	EXP_ARM_V1_TO_V3; \
	FMUL_4S(5, 5, 3); \
	FSUB_4S(5, 26, 5); \
	AND_16B(6, 0, 29); \
	VEOR V6.B16, V5.B16, V5.B16; \
	FADD_4S(5, 5, 26); \
	FMUL_4S(0, 0, 25); \
	FMUL_4S(0, 0, 5)

TEXT ·geluNEON(SB),NOSPLIT,$0-16
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1
	LOAD_GELU_ARM
gelu_arm_loop:
	VLD1 (R0), [V0.S4]
	GELU_ARM_V0
	VST1.P [V0.S4], 16(R0)
	SUBS $4, R1, R1
	BNE gelu_arm_loop
	RET

TEXT ·gegluRowNEON(SB),NOSPLIT,$0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD intermediate+16(FP), R2
	ADD R2<<2, R1, R3
	LOAD_GELU_ARM
geglu_arm_loop:
	VLD1.P 16(R1), [V0.S4]
	GELU_ARM_V0
	VLD1.P 16(R3), [V7.S4]
	FMUL_4S(0, 0, 7)
	VST1.P [V0.S4], 16(R0)
	SUBS $4, R2, R2
	BNE geglu_arm_loop
	RET

TEXT ·expRowNEON(SB),NOSPLIT,$0-36
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD n+16(FP), R2
	MOVW shift+24(FP), R3
	DUP_4S_W(15, 3)
	LOAD_EXP_ARM
	VEOR V14.B16, V14.B16, V14.B16
exprow_arm_loop:
	VLD1.P 16(R1), [V1.S4]
	FSUB_4S(1, 1, 15)
	EXP_ARM_V1_TO_V3
	VST1.P [V3.S4], 16(R0)
	FADD_4S(14, 14, 3)
	SUBS $4, R2, R2
	BNE exprow_arm_loop
	FADDP_4S(14, 14, 14)
	FADDP_4S(14, 14, 14)
	FMOVS F14, ret+32(FP)
	RET

TEXT ·scaleNEON(SB),NOSPLIT,$0-20
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1
	MOVW factor+16(FP), R2
	DUP_4S_W(1, 2)
scale_arm_loop:
	VLD1 (R0), [V0.S4]
	FMUL_4S(0, 0, 1)
	VST1.P [V0.S4], 16(R0)
	SUBS $4, R1, R1
	BNE scale_arm_loop
	RET

TEXT ·rangeNEON(SB),NOSPLIT,$0-32
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1
	MOVD lo+16(FP), R2
	MOVD hi+24(FP), R3
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
rng_arm_loop:
	VLD1.P 16(R0), [V2.S4]
	FMIN_4S(0, 0, 2)
	FMAX_4S(1, 1, 2)
	SUBS $4, R1, R1
	BNE rng_arm_loop
	FMINV_4S(0, 0)
	FMAXV_4S(1, 1)
	FMOVS F0, (R2)
	FMOVS F1, (R3)
	RET

TEXT ·quantizeNEON(SB),NOSPLIT,$0-36
	MOVD dst+0(FP), R0
	MOVD x+8(FP), R1
	MOVD n+16(FP), R2
	MOVW scale+24(FP), R3
	MOVW zero+28(FP), R4
	MOVW xorMask+32(FP), R5
	DUP_4S_W(0, 3) // scale
	DUP_4S_W(1, 4) // zero
	VEOR V2.B16, V2.B16, V2.B16 // 0
	MOVD $·carm(SB), R6
	MOVW 84(R6), R7
	DUP_4S_W(3, 7) // 255
	// Broadcast xorMask byte into all 16 bytes of V6 via R5 * 0x01010101.
	MOVW $0x01010101, R7
	MULW R7, R5, R5
	DUP_4S_W(6, 5)
q_arm_loop:
	VLD1.P 16(R1), [V4.S4]
	FDIV_4S(4, 4, 0)
	FCVTNS_4S(4, 4)
	VADD V1.S4, V4.S4, V4.S4
	SMAX_4S(4, 4, 2)
	SMIN_4S(4, 4, 3)
	UQXTN_4H(4, 4)
	UQXTN_8B(4, 4)
	VEOR V6.B16, V4.B16, V4.B16
	FMOVS F4, (R0)
	ADD $4, R0, R0
	SUBS $4, R2, R2
	BNE q_arm_loop
	RET

TEXT ·layerNormNEON(SB),NOSPLIT,$0-64
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD gain+16(FP), R2
	MOVD bias+24(FP), R3
	MOVD rows+32(FP), R4
	MOVD width+40(FP), R5
	MOVD loOut+48(FP), R6
	MOVD hiOut+56(FP), R7

	SCVTFD R5, F10
	MOVD $·carmf64(SB), R8
	FMOVD 0(R8), F11      // 1.0 (float64)
	FDIVD F10, F11, F10   // invWidth = 1.0 / float64(width)
	FMOVD 8(R8), F12      // eps = 1e-5 (float64)
	VEOR V14.B16, V14.B16, V14.B16 // global lo
	VEOR V15.B16, V15.B16, V15.B16 // global hi

ln_arm_row:
	// Pass 1: mean in float64 (two 2-lane accumulators).
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	MOVD R1, R9
	MOVD R5, R10
ln_arm_mean:
	VLD1.P 16(R9), [V2.S4]
	FCVTL_2D(3, 2)
	FCVTL2_2D(6, 2)
	FADD_2D(0, 0, 3)
	FADD_2D(1, 1, 6)
	SUBS $4, R10, R10
	BNE ln_arm_mean

	FADD_2D(0, 0, 1)
	FADDP_D(0, 0)
	FMULD F10, F0, F0     // mean64
	DUP_2D_D0(7, 0)       // V7.2D = [mean64, mean64]

	// Pass 2: centered variance sum((x - mean64)^2) in float64.
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V8.B16, V8.B16, V8.B16
	MOVD R1, R9
	MOVD R5, R10
ln_arm_var:
	VLD1.P 16(R9), [V2.S4]
	FCVTL_2D(3, 2)
	FCVTL2_2D(6, 2)
	FSUB_2D(3, 3, 7)
	FSUB_2D(6, 6, 7)
	FMLA_2D(1, 3, 3)
	FMLA_2D(8, 6, 6)
	SUBS $4, R10, R10
	BNE ln_arm_var

	FADD_2D(1, 1, 8)
	FADDP_D(1, 1)
	FMULD F10, F1, F1     // var64
	FADDD F12, F1, F1     // var64 + eps
	FSQRTD F1, F1
	FDIVD F1, F11, F1     // invStd64
	FCVTDS F0, F0         // mean32
	FCVTDS F1, F1         // invStd32

	FMOVS F0, R11
	DUP_4S_W(4, 11) // mean32
	FMOVS F1, R11
	DUP_4S_W(5, 11) // invStd32

	MOVD R1, R9
	MOVD R0, R11
	MOVD R2, R12
	MOVD R3, R13
	MOVD R5, R10
	CBNZ R3, ln_arm_bias
	CBNZ R6, ln_arm_range
ln_arm_norm:
	VLD1.P 16(R9), [V2.S4]
	VLD1.P 16(R12), [V3.S4]
	FSUB_4S(2, 2, 4)
	FMUL_4S(2, 2, 5)
	FMUL_4S(2, 2, 3)
	VST1.P [V2.S4], 16(R11)
	SUBS $4, R10, R10
	BNE ln_arm_norm
	B ln_arm_next

ln_arm_range:
	VLD1.P 16(R9), [V2.S4]
	VLD1.P 16(R12), [V3.S4]
	FSUB_4S(2, 2, 4)
	FMUL_4S(2, 2, 5)
	FMUL_4S(2, 2, 3)
	VST1.P [V2.S4], 16(R11)
	FMIN_4S(14, 14, 2)
	FMAX_4S(15, 15, 2)
	SUBS $4, R10, R10
	BNE ln_arm_range
	B ln_arm_next

ln_arm_bias:
	VLD1.P 16(R9), [V2.S4]
	VLD1.P 16(R12), [V3.S4]
	VLD1.P 16(R13), [V6.S4]
	FSUB_4S(2, 2, 4)
	FMUL_4S(2, 2, 5)
	FMUL_4S(2, 2, 3)
	FADD_4S(2, 2, 6)
	VST1.P [V2.S4], 16(R11)
	SUBS $4, R10, R10
	BNE ln_arm_bias

ln_arm_next:
	ADD R5<<2, R0, R0
	ADD R5<<2, R1, R1
	SUBS $1, R4, R4
	BNE ln_arm_row

	CBZ R6, ln_arm_done
	FMINV_4S(14, 14)
	FMAXV_4S(15, 15)
	FMOVS F14, (R6)
	FMOVS F15, (R7)
ln_arm_done:
	RET

TEXT ·addNEON(SB),NOSPLIT,$0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD n+16(FP), R2
add_arm_loop:
	VLD1 (R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	FADD_4S(0, 0, 1)
	VST1.P [V0.S4], 16(R0)
	SUBS $4, R2, R2
	BNE add_arm_loop
	RET

TEXT ·addScaledNEON(SB),NOSPLIT,$0-28
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD n+16(FP), R2
	MOVW scale+24(FP), R3
	DUP_4S_W(2, 3)
addsc_arm_loop:
	VLD1 (R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	FMLA_4S(0, 1, 2)
	VST1.P [V0.S4], 16(R0)
	SUBS $4, R2, R2
	BNE addsc_arm_loop
	RET

TEXT ·ropeNEON(SB),NOSPLIT,$0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD rot+16(FP), R2
	ADD $128, R0, R3
	ADD $128, R1, R4
	ADD $128, R2, R5
	MOVD $8, R6
rope_arm_loop:
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 16(R4), [V1.S4]
	VLD1.P 16(R2), [V2.S4]
	VLD1.P 16(R5), [V3.S4]
	FMUL_4S(4, 0, 2)
	FMLS_4S(4, 1, 3)
	FMUL_4S(5, 1, 2)
	FMLA_4S(5, 0, 3)
	VST1.P [V4.S4], 16(R0)
	VST1.P [V5.S4], 16(R3)
	SUBS $1, R6, R6
	BNE rope_arm_loop
	RET

TEXT ·scoreTileNEON(SB),NOSPLIT,$0-32
	MOVD dst+0(FP), R0
	MOVD query+8(FP), R1
	MOVD keys+16(FP), R2
	MOVD stride+24(FP), R3
	LSL $2, R3, R3
	MOVD $64, R4
	ZERO4(V0, V1, V2, V3)
score_arm_loop:
	LD1R_4S(28, 1)
	ADD $4, R1, R1
	VLD1 (R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	FMLA_4S(0, 4, 28)
	FMLA_4S(1, 5, 28)
	FMLA_4S(2, 6, 28)
	FMLA_4S(3, 7, 28)
	ADD R3, R2, R2
	SUBS $1, R4, R4
	BNE score_arm_loop
	STORE4(R0, V0, V1, V2, V3)
	RET

TEXT ·poolTileNEON(SB),NOSPLIT,$0-32
	MOVD dst+0(FP), R0
	MOVD scores+8(FP), R1
	MOVD values+16(FP), R2
	MOVD n+24(FP), R3
	ZERO4(V0, V1, V2, V3)
	ZERO4(V4, V5, V6, V7)
	ZERO4(V8, V9, V10, V11)
	ZERO4(V12, V13, V14, V15)
pool_arm_loop:
	LD1R_4S(28, 1)
	ADD $4, R1, R1
	VLD1.P 64(R2), [V16.S4, V17.S4, V18.S4, V19.S4]
	FMLA_4S(0, 16, 28)
	FMLA_4S(1, 17, 28)
	FMLA_4S(2, 18, 28)
	FMLA_4S(3, 19, 28)
	VLD1.P 64(R2), [V16.S4, V17.S4, V18.S4, V19.S4]
	FMLA_4S(4, 16, 28)
	FMLA_4S(5, 17, 28)
	FMLA_4S(6, 18, 28)
	FMLA_4S(7, 19, 28)
	VLD1.P 64(R2), [V16.S4, V17.S4, V18.S4, V19.S4]
	FMLA_4S(8, 16, 28)
	FMLA_4S(9, 17, 28)
	FMLA_4S(10, 18, 28)
	FMLA_4S(11, 19, 28)
	VLD1.P 64(R2), [V16.S4, V17.S4, V18.S4, V19.S4]
	FMLA_4S(12, 16, 28)
	FMLA_4S(13, 17, 28)
	FMLA_4S(14, 18, 28)
	FMLA_4S(15, 19, 28)
	SUBS $1, R3, R3
	BNE pool_arm_loop
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	VST1 [V12.S4, V13.S4, V14.S4, V15.S4], (R0)
	RET
