//go:build arm64 && !purego

package matrix

import (
	"math"

	"golang.org/x/sys/cpu"
)

func detectBackend() backend {
	if b, ok := backendForTier(TierI8MM); ok {
		return b
	}
	if b, ok := backendForTier(TierDotProd); ok {
		return b
	}
	if b, ok := backendForTier(TierNEON); ok {
		return b
	}
	return scalarBackend()
}

func supportedTiers() []Tier {
	var tiers []Tier
	for _, t := range []Tier{TierI8MM, TierDotProd, TierNEON, TierScalar} {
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
	case TierI8MM:
		if !cpu.ARM64.HasI8MM {
			return backend{}, false
		}
		return arm64Backend(TierI8MM), true
	case TierDotProd:
		if !cpu.ARM64.HasASIMDDP {
			return backend{}, false
		}
		return arm64Backend(TierDotProd), true
	case TierNEON:
		if !cpu.ARM64.HasASIMD {
			return backend{}, false
		}
		return arm64Backend(TierNEON), true
	default:
		return backend{}, false
	}
}

func arm64Backend(tier Tier) backend {
	b := backend{
		tier:              tier,
		intCols:           16,
		intRows:           6,
		floatCols:         16,
		floatRows:         6,
		packFloat:         packFloatARM64Tile16,
		floatTile:         callFloatTileNEON,
		floatAccum:        callFloatAccumNEON,
		quantize:          quantizeNEONWrap,
		quantizeWithRange: quantizeRangeNEONWrap,
		rangeSlice:        rangeNEONSliceWrap,
		quantizeScale:     quantizeNEONScaleWrap,
		gelu:              geluNEONWrap,
		geglu:             gegluNEONWrap,
		gegluRange:        gegluRangeNEONWrap,
		softmax:           softmaxNEONWrap,
		layerNorm:         layerNormNEONWrap,
		layerNormRange:    layerNormRangeNEONWrap,
		addLayerNormRange: addLayerNormRangeNEONWrap,
		add:               addNEONWrap,
		addScaled:         addScaledNEONWrap,
		rope:              ropeNEONWrap,
		scores64:          vectorScoresNEON,
		pool64:            vectorPoolNEON,
	}
	switch tier {
	case TierI8MM:
		b.intCols = 16
		b.intRows = 6
		b.packInt8 = packInt8ARM64Tile16
		b.intTile = callIntTileUSDOT
	case TierDotProd:
		b.intCols = 16
		b.intRows = 6
		b.quantXor = 0x80 // u8 -> s8 shift absorbed into negZero = 128 - zero
		b.packInt8 = packInt8ARM64Tile16
		b.intTile = callIntTileSDOT
	case TierNEON:
		b.packInt8 = nil
		b.intTile = nil
	}
	return b
}

func packInt8ARM64Tile16(in, out int, w []byte, _ bool) ([]int8, int) {
	return packInt8Cols(in, out, 16, w)
}

func packFloatARM64Tile16(in, out int, w []float32) ([]float32, int) {
	return packFloatCols(in, out, 16, w)
}

func callIntTileUSDOT(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32, remCols int, _ bool) {
	if remCols == 16 {
		intTileUSDOT(dst, x, w, groups, stride, rows, sums, scales, negZero, xScale)
		return
	}
	var tmp [6 * 16]float32
	intTileUSDOT(&tmp[0], x, w, groups, 16, rows, sums, scales, negZero, xScale)
	copyTileRows(dst, stride, tmp[:], 16, rows, remCols)
}

func callIntTileSDOT(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32, remCols int, _ bool) {
	if remCols == 16 {
		intTileSDOT(dst, x, w, groups, stride, rows, sums, scales, negZero, xScale)
		return
	}
	var tmp [6 * 16]float32
	intTileSDOT(&tmp[0], x, w, groups, 16, rows, sums, scales, negZero, xScale)
	copyTileRows(dst, stride, tmp[:], 16, rows, remCols)
}

func callFloatTileNEON(dst, x, w *float32, groups, stride, rows, remCols int) {
	if remCols == 16 {
		floatTileNEON(dst, x, w, groups, stride, rows)
		return
	}
	var tmp [6 * 16]float32
	floatTileNEON(&tmp[0], x, w, groups, 16, rows)
	copyTileRows(dst, stride, tmp[:], 16, rows, remCols)
}

func callFloatAccumNEON(dst, x, w *float32, groups, xStride, dstStride, rows, remCols int) {
	if remCols == 16 {
		floatAccumNEON(dst, x, w, groups, xStride, dstStride, rows)
		return
	}
	var tmp [6 * 16]float32
	loadTileRows(tmp[:], 16, dst, dstStride, rows, remCols)
	floatAccumNEON(&tmp[0], x, w, groups, xStride, 16, rows)
	copyTileRows(dst, dstStride, tmp[:], 16, rows, remCols)
}

func rangeNEONSliceWrap(x []float32) (float32, float32) {
	if len(x) < 16 || len(x)%4 != 0 {
		return scalarRangeSlice(x)
	}
	var lo, hi float32
	rangeNEON(&x[0], len(x), &lo, &hi)
	return lo, hi
}

func quantizeNEONScaleWrap(dst []byte, x []float32, scale float32, zero int32, xorMask byte) {
	if len(x) < 16 || len(x)%4 != 0 {
		scalarQuantizeScale(dst, x, scale, zero, xorMask)
		return
	}
	quantizeNEON(&dst[0], &x[0], len(x), scale, zero, uint32(xorMask))
}

func quantizeNEONWrap(dst []byte, x []float32, xorMask byte) (float32, int32) {
	if len(x) < 16 || len(x)%4 != 0 {
		return scalarQuantize(dst, x, xorMask)
	}
	lo, hi := rangeNEONSliceWrap(x)
	return quantizeRangeNEONWrap(dst, x, lo, hi, xorMask)
}

func quantizeRangeNEONWrap(dst []byte, x []float32, lo, hi float32, xorMask byte) (float32, int32) {
	if len(x) < 16 || len(x)%4 != 0 {
		return scalarQuantizeWithRange(dst, x, lo, hi, xorMask)
	}
	if lo > 0 {
		lo = 0
	}
	if hi < 0 {
		hi = 0
	}
	scale, zero := quantizationRange(lo, hi)
	quantizeNEON(&dst[0], &x[0], len(x), scale, zero, uint32(xorMask))
	return scale, zero
}

func geluNEONWrap(x []float32) {
	n := len(x) &^ 3
	if n > 0 {
		geluNEON(&x[0], n)
	}
	if n < len(x) {
		scalarGeLU(x[n:])
	}
}

func gegluRangeNEONWrap(dst, src []float32, rows, intermediate int) (float32, float32) {
	if rows <= 0 || intermediate <= 0 {
		return 0, 0
	}
	gegluNEONWrap(dst, src, rows, intermediate)
	return rangeNEONSliceWrap(dst[:rows*intermediate])
}

func addLayerNormRangeNEONWrap(x, delta, dst, gain []float32, rows int) (float32, float32) {
	if rows <= 0 || len(gain) == 0 {
		return 0, 0
	}
	n := rows * len(gain)
	addNEONWrap(x[:n], delta[:n])
	return layerNormRangeNEONWrap(dst[:n], x[:n], gain, rows)
}

func gegluNEONWrap(dst, src []float32, rows, intermediate int) {
	if rows <= 0 || intermediate <= 0 {
		return
	}
	if intermediate%4 != 0 {
		scalarGeGLU(dst, src, rows, intermediate)
		return
	}
	for r := range rows {
		gegluRowNEON(&dst[r*intermediate], &src[r*2*intermediate], intermediate)
	}
}

func expRowInPlaceNEON(x []float32, shift float32) float32 {
	n := len(x) &^ 3
	var sum float32
	if n > 0 {
		sum = expRowNEON(&x[0], &x[0], n, shift)
	}
	for i := n; i < len(x); i++ {
		e := float32(math.Exp(float64(x[i] - shift)))
		x[i] = e
		sum += e
	}
	return sum
}

func softmaxNEONWrap(x []float32) {
	if len(x) < 4 {
		scalarSoftmax(x)
		return
	}
	peak := x[0]
	for _, v := range x[1:] {
		if v > peak {
			peak = v
		}
	}
	sum := expRowInPlaceNEON(x, peak)
	inv := 1 / sum
	n := len(x) &^ 3
	if n > 0 {
		scaleNEON(&x[0], n, inv)
	}
	for i := n; i < len(x); i++ {
		x[i] *= inv
	}
}

func layerNormNEONWrap(dst, src, gain, bias []float32, rows int) {
	width := len(gain)
	if rows <= 0 || width <= 0 {
		return
	}
	if width%4 != 0 {
		scalarLayerNorm(dst, src, gain, bias, rows)
		return
	}
	var biasPtr *float32
	if len(bias) == width {
		biasPtr = &bias[0]
	}
	layerNormNEON(&dst[0], &src[0], &gain[0], biasPtr, rows, width, nil, nil)
}

func layerNormRangeNEONWrap(dst, src, gain []float32, rows int) (float32, float32) {
	width := len(gain)
	if rows <= 0 || width <= 0 {
		return 0, 0
	}
	if width%4 != 0 {
		return scalarLayerNormRange(dst, src, gain, rows)
	}
	var lo, hi float32
	layerNormNEON(&dst[0], &src[0], &gain[0], nil, rows, width, &lo, &hi)
	return lo, hi
}

func addNEONWrap(dst, src []float32) {
	n := len(src) &^ 3
	if n > 0 {
		addNEON(&dst[0], &src[0], n)
	}
	if n < len(src) {
		scalarAdd(dst[n:], src[n:])
	}
}

func addScaledNEONWrap(dst, src []float32, scale float32) {
	n := len(src) &^ 3
	if n > 0 {
		addScaledNEON(&dst[0], &src[0], n, scale)
	}
	if n < len(src) {
		scalarAddScaled(dst[n:], src[n:], scale)
	}
}

func ropeNEONWrap(dst, src, rot []float32) {
	ropeNEON(&dst[0], &src[0], &rot[0])
}

func vectorScoresNEON(dst, query, keys []float32, stride int) bool {
	i := 0
	for ; i+16 <= len(dst); i += 16 {
		scoreTileNEON(&dst[i], &query[0], &keys[i], stride)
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

func vectorPoolNEON(dst, scores, values []float32) bool {
	poolTileNEON(&dst[0], &scores[0], &values[0], len(scores))
	return true
}

//go:noescape
func intTileUSDOT(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32)

//go:noescape
func intTileSDOT(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32)

//go:noescape
func floatTileNEON(dst, x, w *float32, groups, stride, rows int)

//go:noescape
func floatAccumNEON(dst, x, w *float32, groups, xStride, dstStride, rows int)

//go:noescape
func rangeNEON(x *float32, n int, lo, hi *float32)

//go:noescape
func quantizeNEON(dst *byte, x *float32, n int, scale float32, zero int32, xorMask uint32)

//go:noescape
func geluNEON(x *float32, n int)

//go:noescape
func gegluRowNEON(dst, src *float32, intermediate int)

//go:noescape
func expRowNEON(dst, src *float32, n int, shift float32) float32

//go:noescape
func scaleNEON(x *float32, n int, factor float32)

//go:noescape
func layerNormNEON(dst, src, gain, bias *float32, rows, width int, loOut, hiOut *float32)

//go:noescape
func addNEON(dst, src *float32, n int)

//go:noescape
func addScaledNEON(dst, src *float32, n int, scale float32)

//go:noescape
func ropeNEON(dst, src, rot *float32)

//go:noescape
func scoreTileNEON(dst, query, keys *float32, stride int)

//go:noescape
func poolTileNEON(dst, scores, values *float32, n int)
