//go:build amd64 && !purego

package matrix

import "golang.org/x/sys/cpu"

func detectBackend() backend {
	if b, ok := backendForTier(TierAVX512); ok {
		return b
	}
	if b, ok := backendForTier(TierAVXVNNI); ok {
		return b
	}
	if b, ok := backendForTier(TierAVX2); ok {
		return b
	}
	return scalarBackend()
}

func supportedTiers() []Tier {
	var tiers []Tier
	for _, t := range []Tier{TierAVX512, TierAVXVNNI, TierAVX2, TierScalar} {
		if _, ok := backendForTier(t); ok {
			tiers = append(tiers, t)
		}
	}
	return tiers
}

func backendForTier(t Tier) (backend, bool) {
	switch t {
	case TierScalar:
		return scalarBackend(), true
	case TierAVX512:
		if !cpu.X86.HasAVX512F || !cpu.X86.HasAVX512VNNI || !cpu.X86.HasAVX512BW {
			return backend{}, false
		}
		return avx512Backend(), true
	case TierAVXVNNI:
		if !cpu.X86.HasAVXVNNI || !cpu.X86.HasAVX2 || !cpu.X86.HasFMA {
			return backend{}, false
		}
		return avx2Backend(TierAVXVNNI), true
	case TierAVX2:
		if !cpu.X86.HasAVX2 || !cpu.X86.HasFMA {
			return backend{}, false
		}
		return avx2Backend(TierAVX2), true
	default:
		return backend{}, false
	}
}

func avx512Backend() backend {
	return backend{
		tier:              TierAVX512,
		intCols:           64,
		intRows:           6,
		floatCols:         64,
		floatRows:         6,
		packInt8:          packInt8Tile64,
		intTile:           callIntTile512,
		packFloat:         packFloatTile64,
		floatTile:         callFloatTile512,
		floatAccum:        callFloatAccum512,
		quantize:          quantize512Wrap,
		quantizeWithRange: quantizeRange512Wrap,
		rangeSlice:        range512SliceWrap,
		quantizeScale:     quantize512ScaleWrap,
		gelu:              gelu512Wrap,
		geglu:             geglu512Wrap,
		gegluRange:        gegluRange512Wrap,
		softmax:           softmax512Wrap,
		layerNorm:         layerNorm512Wrap,
		layerNormRange:    layerNormRange512Wrap,
		addLayerNormRange: addLayerNormRange512Wrap,
		add:               add512Wrap,
		addScaled:         addScaled512Wrap,
		rope:              rope512Wrap,
		scores64:          vectorScores512,
		pool64:            vectorPool512,
	}
}

func avx2Backend(tier Tier) backend {
	rows := 4
	tileFn := callIntTileAVX2
	if tier == TierAVXVNNI {
		rows = 6
		tileFn = callIntTileAVXVNNI
	}
	return backend{
		tier:              tier,
		intCols:           16,
		intRows:           rows,
		floatCols:         16,
		floatRows:         6,
		packInt8:          packInt8Tile16,
		intTile:           tileFn,
		packFloat:         packFloatTile16,
		floatTile:         callFloatTileAVX2,
		floatAccum:        callFloatAccumAVX2,
		quantize:          quantizeAVX2Wrap,
		quantizeWithRange: quantizeRangeAVX2Wrap,
		rangeSlice:        rangeAVX2SliceWrap,
		quantizeScale:     quantizeAVX2ScaleWrap,
		gelu:              geluAVX2Wrap,
		geglu:             gegluAVX2Wrap,
		gegluRange:        gegluRangeAVX2Wrap,
		softmax:           softmaxAVX2Wrap,
		layerNorm:         layerNormAVX2Wrap,
		layerNormRange:    layerNormRangeAVX2Wrap,
		addLayerNormRange: addLayerNormRangeAVX2Wrap,
		add:               addAVX2Wrap,
		addScaled:         addScaledAVX2Wrap,
		rope:              ropeAVX2Wrap,
		scores64:          vectorScoresAVX2,
		pool64:            vectorPoolAVX2,
	}
}

func packInt8Tile64(in, out int, w []byte, _ bool) ([]int8, int) {
	return packInt8Cols(in, out, 64, w)
}

func packInt8Tile16(in, out int, w []byte, _ bool) ([]int8, int) {
	return packInt8Cols(in, out, 16, w)
}

func packFloatTile64(in, out int, w []float32) ([]float32, int) {
	return packFloatCols(in, out, 64, w)
}

func packFloatTile16(in, out int, w []float32) ([]float32, int) {
	return packFloatCols(in, out, 16, w)
}

func mask64(rem int) uint64 {
	if rem >= 64 {
		return ^uint64(0)
	}
	return (uint64(1) << rem) - 1
}

func callIntTile512(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32, remCols int, _ bool) {
	intTile512(dst, x, w, groups, stride, rows, sums, scales, negZero, xScale, mask64(remCols))
}

func callFloatTile512(dst, x, w *float32, groups, stride, rows, remCols int) {
	floatTile512(dst, x, w, groups, stride, rows, mask64(remCols))
}

func callFloatAccum512(dst, x, w *float32, groups, xStride, dstStride, rows, remCols int) {
	floatAccum512(dst, x, w, groups, xStride, dstStride, rows, mask64(remCols))
}

func callIntTileAVXVNNI(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32, remCols int, _ bool) {
	if remCols == 16 {
		intTileAVXVNNI(dst, x, w, groups, stride, rows, sums, scales, negZero, xScale)
		return
	}
	var tmp [6 * 16]float32
	intTileAVXVNNI(&tmp[0], x, w, groups, 16, rows, sums, scales, negZero, xScale)
	copyTileRows(dst, stride, tmp[:], 16, rows, remCols)
}

func callIntTileAVX2(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32, remCols int, safeU8S8 bool) {
	if remCols == 16 {
		if safeU8S8 {
			intTileAVX2Safe(dst, x, w, groups, stride, rows, sums, scales, negZero, xScale)
		} else {
			intTileAVX2Wide(dst, x, w, groups, stride, rows, sums, scales, negZero, xScale)
		}
		return
	}
	var tmp [4 * 16]float32
	if safeU8S8 {
		intTileAVX2Safe(&tmp[0], x, w, groups, 16, rows, sums, scales, negZero, xScale)
	} else {
		intTileAVX2Wide(&tmp[0], x, w, groups, 16, rows, sums, scales, negZero, xScale)
	}
	copyTileRows(dst, stride, tmp[:], 16, rows, remCols)
}

func callFloatTileAVX2(dst, x, w *float32, groups, stride, rows, remCols int) {
	if remCols == 16 {
		floatTileAVX2(dst, x, w, groups, stride, rows)
		return
	}
	var tmp [6 * 16]float32
	floatTileAVX2(&tmp[0], x, w, groups, 16, rows)
	copyTileRows(dst, stride, tmp[:], 16, rows, remCols)
}

func callFloatAccumAVX2(dst, x, w *float32, groups, xStride, dstStride, rows, remCols int) {
	if remCols == 16 {
		floatAccumAVX2(dst, x, w, groups, xStride, dstStride, rows)
		return
	}
	var tmp [6 * 16]float32
	loadTileRows(tmp[:], 16, dst, dstStride, rows, remCols)
	floatAccumAVX2(&tmp[0], x, w, groups, xStride, 16, rows)
	copyTileRows(dst, dstStride, tmp[:], 16, rows, remCols)
}

// --- AVX-512 wrappers ---

func range512SliceWrap(x []float32) (float32, float32) {
	if len(x) < 64 || len(x)%16 != 0 {
		return scalarRangeSlice(x)
	}
	var lo, hi [16]float32
	range16(&x[0], len(x), &lo, &hi)
	var low, high float32
	for i := range lo {
		if lo[i] < low || lo[i] != lo[i] {
			low = lo[i]
		}
		if hi[i] > high || hi[i] != hi[i] {
			high = hi[i]
		}
	}
	return low, high
}

func quantize512ScaleWrap(dst []byte, x []float32, scale float32, zero int32, xorMask byte) {
	if xorMask != 0 || len(x) < 64 || len(x)%16 != 0 {
		scalarQuantizeScale(dst, x, scale, zero, xorMask)
		return
	}
	quantize16(&dst[0], &x[0], len(x), scale, zero)
}

func quantize512Wrap(dst []byte, x []float32, xorMask byte) (float32, int32) {
	if xorMask != 0 || len(x) < 64 || len(x)%16 != 0 {
		return scalarQuantize(dst, x, xorMask)
	}
	low, high := range512SliceWrap(x)
	scale, zero := quantizationRange(low, high)
	quantize16(&dst[0], &x[0], len(x), scale, zero)
	return scale, zero
}

func quantizeRange512Wrap(dst []byte, x []float32, lo, hi float32, xorMask byte) (float32, int32) {
	if xorMask != 0 || len(x) < 64 || len(x)%16 != 0 {
		return scalarQuantizeWithRange(dst, x, lo, hi, xorMask)
	}
	if lo > 0 {
		lo = 0
	}
	if hi < 0 {
		hi = 0
	}
	scale, zero := quantizationRange(lo, hi)
	quantize16(&dst[0], &x[0], len(x), scale, zero)
	return scale, zero
}

func gelu512Wrap(x []float32) {
	n := len(x) &^ 15
	if n > 0 {
		gelu512(&x[0], n)
	}
	if n < len(x) {
		scalarGeLU(x[n:])
	}
}

func gegluRange512Wrap(dst, src []float32, rows, intermediate int) (float32, float32) {
	if rows <= 0 || intermediate <= 0 {
		return 0, 0
	}
	if intermediate%16 != 0 {
		return scalarGeGLURange(dst, src, rows, intermediate)
	}
	var lo, hi float32
	gegluRange512(&dst[0], &src[0], rows, intermediate, &lo, &hi)
	return lo, hi
}

func addLayerNormRange512Wrap(x, delta, dst, gain []float32, rows int) (float32, float32) {
	width := len(gain)
	if rows <= 0 || width <= 0 {
		return 0, 0
	}
	if width%16 != 0 {
		return scalarAddLayerNormRange(x, delta, dst, gain, rows)
	}
	var lo, hi float32
	addLayerNorm512(&x[0], &delta[0], &dst[0], &gain[0], rows, width, &lo, &hi)
	return lo, hi
}

func geglu512Wrap(dst, src []float32, rows, intermediate int) {
	if rows <= 0 || intermediate <= 0 {
		return
	}
	if intermediate%16 != 0 {
		scalarGeGLU(dst, src, rows, intermediate)
		return
	}
	for r := range rows {
		gegluRow512(&dst[r*intermediate], &src[r*2*intermediate], intermediate)
	}
}

func softmax512Wrap(x []float32) {
	if len(x) < 16 {
		scalarSoftmax(x)
		return
	}
	softmax512(&x[0], len(x))
}

func layerNorm512Wrap(dst, src, gain, bias []float32, rows int) {
	width := len(gain)
	if rows <= 0 || width <= 0 {
		return
	}
	if width%16 != 0 {
		scalarLayerNorm(dst, src, gain, bias, rows)
		return
	}
	var biasPtr *float32
	if len(bias) == width {
		biasPtr = &bias[0]
	}
	layerNorm512(&dst[0], &src[0], &gain[0], biasPtr, rows, width, nil, nil)
}

func layerNormRange512Wrap(dst, src, gain []float32, rows int) (float32, float32) {
	width := len(gain)
	if rows <= 0 || width <= 0 {
		return 0, 0
	}
	if width%16 != 0 {
		return scalarLayerNormRange(dst, src, gain, rows)
	}
	var lo, hi float32
	layerNorm512(&dst[0], &src[0], &gain[0], nil, rows, width, &lo, &hi)
	return lo, hi
}

func add512Wrap(dst, src []float32) {
	n := len(src) &^ 15
	if n > 0 {
		add512(&dst[0], &src[0], n)
	}
	if n < len(src) {
		scalarAdd(dst[n:], src[n:])
	}
}

func addScaled512Wrap(dst, src []float32, scale float32) {
	n := len(src) &^ 15
	if n > 0 {
		addScaled512(&dst[0], &src[0], n, scale)
	}
	if n < len(src) {
		scalarAddScaled(dst[n:], src[n:], scale)
	}
}

func rope512Wrap(dst, src, rot []float32) {
	rope512(&dst[0], &src[0], &rot[0])
}

func vectorScores512(dst, query, keys []float32, stride int) bool {
	for i := 0; i < len(dst); i += 64 {
		mask := mask64(min(64, len(dst)-i))
		scoreTile(&dst[i], &query[0], &keys[i], stride, mask)
	}
	return true
}

func vectorPool512(dst, scores, values []float32) bool {
	poolTile(&dst[0], &scores[0], &values[0], len(scores))
	return true
}

// --- AVX2 / AVX-VNNI wrappers ---

func rangeAVX2SliceWrap(x []float32) (float32, float32) {
	if len(x) < 32 || len(x)%8 != 0 {
		return scalarRangeSlice(x)
	}
	var lo, hi [8]float32
	range8(&x[0], len(x), &lo, &hi)
	var low, high float32
	for i := range lo {
		if lo[i] < low || lo[i] != lo[i] {
			low = lo[i]
		}
		if hi[i] > high || hi[i] != hi[i] {
			high = hi[i]
		}
	}
	return low, high
}

func quantizeAVX2ScaleWrap(dst []byte, x []float32, scale float32, zero int32, xorMask byte) {
	if xorMask != 0 || len(x) < 32 || len(x)%8 != 0 {
		scalarQuantizeScale(dst, x, scale, zero, xorMask)
		return
	}
	quantize8(&dst[0], &x[0], len(x), scale, zero)
}

func quantizeAVX2Wrap(dst []byte, x []float32, xorMask byte) (float32, int32) {
	if xorMask != 0 || len(x) < 32 || len(x)%8 != 0 {
		return scalarQuantize(dst, x, xorMask)
	}
	low, high := rangeAVX2SliceWrap(x)
	scale, zero := quantizationRange(low, high)
	quantize8(&dst[0], &x[0], len(x), scale, zero)
	return scale, zero
}

func quantizeRangeAVX2Wrap(dst []byte, x []float32, lo, hi float32, xorMask byte) (float32, int32) {
	if xorMask != 0 || len(x) < 32 || len(x)%8 != 0 {
		return scalarQuantizeWithRange(dst, x, lo, hi, xorMask)
	}
	if lo > 0 {
		lo = 0
	}
	if hi < 0 {
		hi = 0
	}
	scale, zero := quantizationRange(lo, hi)
	quantize8(&dst[0], &x[0], len(x), scale, zero)
	return scale, zero
}

func geluAVX2Wrap(x []float32) {
	n := len(x) &^ 7
	if n > 0 {
		geluAVX2(&x[0], n)
	}
	if n < len(x) {
		scalarGeLU(x[n:])
	}
}

func gegluRangeAVX2Wrap(dst, src []float32, rows, intermediate int) (float32, float32) {
	if rows <= 0 || intermediate <= 0 {
		return 0, 0
	}
	if intermediate%8 != 0 {
		return scalarGeGLURange(dst, src, rows, intermediate)
	}
	var lo, hi float32
	gegluRangeAVX2(&dst[0], &src[0], rows, intermediate, &lo, &hi)
	return lo, hi
}

func addLayerNormRangeAVX2Wrap(x, delta, dst, gain []float32, rows int) (float32, float32) {
	width := len(gain)
	if rows <= 0 || width <= 0 {
		return 0, 0
	}
	if width%8 != 0 {
		return scalarAddLayerNormRange(x, delta, dst, gain, rows)
	}
	var lo, hi float32
	addLayerNormAVX2(&x[0], &delta[0], &dst[0], &gain[0], rows, width, &lo, &hi)
	return lo, hi
}

func gegluAVX2Wrap(dst, src []float32, rows, intermediate int) {
	if rows <= 0 || intermediate <= 0 {
		return
	}
	if intermediate%8 != 0 {
		scalarGeGLU(dst, src, rows, intermediate)
		return
	}
	for r := range rows {
		gegluRowAVX2(&dst[r*intermediate], &src[r*2*intermediate], intermediate)
	}
}

func softmaxAVX2Wrap(x []float32) {
	if len(x) < 8 {
		scalarSoftmax(x)
		return
	}
	softmaxAVX2(&x[0], len(x))
}

func layerNormAVX2Wrap(dst, src, gain, bias []float32, rows int) {
	width := len(gain)
	if rows <= 0 || width <= 0 {
		return
	}
	if width%8 != 0 {
		scalarLayerNorm(dst, src, gain, bias, rows)
		return
	}
	var biasPtr *float32
	if len(bias) == width {
		biasPtr = &bias[0]
	}
	layerNormAVX2(&dst[0], &src[0], &gain[0], biasPtr, rows, width, nil, nil)
}

func layerNormRangeAVX2Wrap(dst, src, gain []float32, rows int) (float32, float32) {
	width := len(gain)
	if rows <= 0 || width <= 0 {
		return 0, 0
	}
	if width%8 != 0 {
		return scalarLayerNormRange(dst, src, gain, rows)
	}
	var lo, hi float32
	layerNormAVX2(&dst[0], &src[0], &gain[0], nil, rows, width, &lo, &hi)
	return lo, hi
}

func addAVX2Wrap(dst, src []float32) {
	n := len(src) &^ 7
	if n > 0 {
		addAVX2(&dst[0], &src[0], n)
	}
	if n < len(src) {
		scalarAdd(dst[n:], src[n:])
	}
}

func addScaledAVX2Wrap(dst, src []float32, scale float32) {
	n := len(src) &^ 7
	if n > 0 {
		addScaledAVX2(&dst[0], &src[0], n, scale)
	}
	if n < len(src) {
		scalarAddScaled(dst[n:], src[n:], scale)
	}
}

func ropeAVX2Wrap(dst, src, rot []float32) {
	ropeAVX2(&dst[0], &src[0], &rot[0])
}

func vectorScoresAVX2(dst, query, keys []float32, stride int) bool {
	i := 0
	for ; i+16 <= len(dst); i += 16 {
		scoreTileAVX2(&dst[i], &query[0], &keys[i], stride)
	}
	for ; i < len(dst); i++ {
		var s float32
		for d := range 64 {
			s += query[d] * keys[d*stride+i]
		}
		dst[i] = s
	}
	return true
}

func vectorPoolAVX2(dst, scores, values []float32) bool {
	poolTileAVX2(&dst[0], &scores[0], &values[0], len(scores))
	return true
}

// --- AVX-512 assembly declarations ---

//go:noescape
func intTile512(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32, colMask uint64)

//go:noescape
func floatTile512(dst, x, w *float32, groups, stride, rows int, colMask uint64)

//go:noescape
func floatAccum512(dst, x, w *float32, groups, xStride, dstStride, rows int, colMask uint64)

//go:noescape
func range16(x *float32, n int, lo, hi *[16]float32)

//go:noescape
func quantize16(dst *byte, x *float32, n int, scale float32, zero int32)

//go:noescape
func gelu512(x *float32, n int)

//go:noescape
func gegluRow512(dst, src *float32, intermediate int)

//go:noescape
func gegluRange512(dst, src *float32, rows, intermediate int, loOut, hiOut *float32)

//go:noescape
func addLayerNorm512(x, delta, dst, gain *float32, rows, width int, loOut, hiOut *float32)

//go:noescape
func softmax512(x *float32, n int)

//go:noescape
func layerNorm512(dst, src, gain, bias *float32, rows, width int, loOut, hiOut *float32)

//go:noescape
func add512(dst, src *float32, n int)

//go:noescape
func addScaled512(dst, src *float32, n int, scale float32)

//go:noescape
func rope512(dst, src, rot *float32)

//go:noescape
func scoreTile(dst, query, keys *float32, stride int, mask uint64)

//go:noescape
func poolTile(dst, scores, values *float32, n int)

// --- AVX-VNNI & AVX2+FMA assembly declarations ---

//go:noescape
func intTileAVXVNNI(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32)

//go:noescape
func intTileAVX2Safe(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32)

//go:noescape
func intTileAVX2Wide(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32)

//go:noescape
func floatTileAVX2(dst, x, w *float32, groups, stride, rows int)

//go:noescape
func floatAccumAVX2(dst, x, w *float32, groups, xStride, dstStride, rows int)

//go:noescape
func range8(x *float32, n int, lo, hi *[8]float32)

//go:noescape
func quantize8(dst *byte, x *float32, n int, scale float32, zero int32)

//go:noescape
func geluAVX2(x *float32, n int)

//go:noescape
func gegluRowAVX2(dst, src *float32, intermediate int)

//go:noescape
func gegluRangeAVX2(dst, src *float32, rows, intermediate int, loOut, hiOut *float32)

//go:noescape
func addLayerNormAVX2(x, delta, dst, gain *float32, rows, width int, loOut, hiOut *float32)

//go:noescape
func softmaxAVX2(x *float32, n int)

//go:noescape
func layerNormAVX2(dst, src, gain, bias *float32, rows, width int, loOut, hiOut *float32)

//go:noescape
func addAVX2(dst, src *float32, n int)

//go:noescape
func addScaledAVX2(dst, src *float32, n int, scale float32)

//go:noescape
func ropeAVX2(dst, src, rot *float32)

//go:noescape
func scoreTileAVX2(dst, query, keys *float32, stride int)

//go:noescape
func poolTileAVX2(dst, scores, values *float32, n int)
