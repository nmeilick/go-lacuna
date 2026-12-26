//go:build arm64 && !purego

#include "textflag.h"

TEXT ·cpuPause(SB),NOSPLIT,$0-0
	YIELD
	YIELD
	YIELD
	YIELD
	RET
