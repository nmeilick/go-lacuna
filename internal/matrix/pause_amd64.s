//go:build amd64 && !purego

#include "textflag.h"

TEXT ·cpuPause(SB),NOSPLIT,$0-0
	PAUSE
	PAUSE
	PAUSE
	PAUSE
	RET
