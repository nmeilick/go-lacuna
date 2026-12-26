package matrix

import (
	"math"
)

// Tier identifies the active SIMD instruction set tier.
type Tier uint8

const (
	TierScalar Tier = iota
	TierAVX2
	TierAVXVNNI
	TierAVX512
	TierNEON
	TierDotProd
	TierI8MM
)

func (t Tier) String() string {
	switch t {
	case TierScalar:
		return "scalar"
	case TierAVX2:
		return "avx2"
	case TierAVXVNNI:
		return "avx-vnni"
	case TierAVX512:
		return "avx512-vnni"
	case TierNEON:
		return "arm64-neon"
	case TierDotProd:
		return "arm64-dotprod"
	case TierI8MM:
		return "arm64-i8mm"
	default:
		return "unknown"
	}
}

// ParseTier parses a canonical SIMD tier name returned by Tier.String.
func ParseTier(name string) (Tier, bool) {
	switch name {
	case "scalar":
		return TierScalar, true
	case "avx2":
		return TierAVX2, true
	case "avx-vnni":
		return TierAVXVNNI, true
	case "avx512-vnni":
		return TierAVX512, true
	case "arm64-neon":
		return TierNEON, true
	case "arm64-dotprod":
		return TierDotProd, true
	case "arm64-i8mm":
		return TierI8MM, true
	default:
		return TierScalar, false
	}
}

type backend struct {
	tier      Tier
	intCols   int
	intRows   int
	floatCols int
	floatRows int
	quantXor  byte // 0x80 on ARM64 SDOT to convert u8 -> s8 cleanly

	// Matrix tile kernels
	packInt8   func(in, out int, weights []byte, safeU8S8 bool) ([]int8, int)
	intTile    func(dst *float32, x *byte, w *int8, groups, stride, rows int, sums *int32, scales *float32, negZero int32, xScale float32, remCols int, safeU8S8 bool)
	packFloat  func(in, out int, weights []float32) ([]float32, int)
	floatTile  func(dst, x, w *float32, groups, stride, rows, remCols int)
	floatAccum func(dst, x, w *float32, groups, xStride, dstStride, rows, remCols int)

	// Vector & elementwise primitives
	quantize          func(dst []byte, x []float32, xorMask byte) (float32, int32)
	quantizeWithRange func(dst []byte, x []float32, lo, hi float32, xorMask byte) (float32, int32)
	rangeSlice        func(x []float32) (float32, float32)
	quantizeScale     func(dst []byte, x []float32, scale float32, zero int32, xorMask byte)
	gelu              func(x []float32)
	geglu             func(dst, src []float32, rows, intermediate int)
	gegluRange        func(dst, src []float32, rows, intermediate int) (lo, hi float32)
	softmax           func(x []float32)
	layerNorm         func(dst, src, gain, bias []float32, rows int)
	layerNormRange    func(dst, src, gain []float32, rows int) (lo, hi float32)
	addLayerNormRange func(x, delta, dst, gain []float32, rows int) (lo, hi float32)
	add               func(dst, src []float32)
	addScaled         func(dst, src []float32, scale float32)
	rope              func(dst, src, rot []float32)
	scores64          func(dst, query, keys []float32, stride int) bool
	pool64            func(dst, scores, values []float32) bool
}

var activeBackend = detectBackend()

// ActiveTier returns the SIMD tier currently used by the package.
func ActiveTier() Tier { return activeBackend.tier }

// SupportedTiers returns all SIMD tiers runnable on the current processor
// (highest priority first, always ending with TierScalar).
func SupportedTiers() []Tier { return supportedTiers() }

// SetTier switches the active backend for testing and benchmarking.
// It panics if the host CPU does not support the requested tier.
func SetTier(t Tier) {
	b, ok := backendForTier(t)
	if !ok {
		panic("matrix: unsupported CPU tier " + t.String())
	}
	activeBackend = b
}

func scalarBackend() backend {
	return backend{
		tier:              TierScalar,
		intCols:           64,
		intRows:           1,
		floatCols:         64,
		floatRows:         1,
		quantize:          scalarQuantize,
		quantizeWithRange: scalarQuantizeWithRange,
		rangeSlice:        scalarRangeSlice,
		quantizeScale:     scalarQuantizeScale,
		gelu:              scalarGeLU,
		geglu:             scalarGeGLU,
		gegluRange:        scalarGeGLURange,
		softmax:           scalarSoftmax,
		layerNorm:         scalarLayerNorm,
		layerNormRange:    scalarLayerNormRange,
		addLayerNormRange: scalarAddLayerNormRange,
		add:               scalarAdd,
		addScaled:         scalarAddScaled,
		rope:              scalarRoPE,
	}
}

func scalarRangeSlice(x []float32) (lo, hi float32) {
	for _, v := range x {
		if v < lo || v != v {
			lo = v
		}
		if v > hi || v != v {
			hi = v
		}
	}
	return lo, hi
}

func scalarQuantizeScale(dst []byte, x []float32, scale float32, zero int32, xorMask byte) {
	for i, v := range x {
		q := int32(math.RoundToEven(float64(v/scale))) + zero
		dst[i] = byte(min(max(q, 0), 255)) ^ xorMask
	}
}

func scalarQuantize(dst []byte, x []float32, xorMask byte) (float32, int32) {
	lo, hi := scalarRangeSlice(x)
	return scalarQuantizeWithRange(dst, x, lo, hi, xorMask)
}

func scalarQuantizeWithRange(dst []byte, x []float32, lo, hi float32, xorMask byte) (float32, int32) {
	if lo > 0 {
		lo = 0
	}
	if hi < 0 {
		hi = 0
	}
	scale, zero := quantizationRange(lo, hi)
	scalarQuantizeScale(dst, x, scale, zero, xorMask)
	return scale, zero
}

func scalarGeLUVal(v float32) float32 {
	return v * (1 + float32(math.Erf(float64(v/float32(math.Sqrt2))))) * 0.5
}

func scalarGeLU(x []float32) {
	for i, v := range x {
		x[i] = scalarGeLUVal(v)
	}
}

func scalarGeGLU(dst, src []float32, rows, intermediate int) {
	stride := 2 * intermediate
	for r := range rows {
		in := src[r*stride:][:stride]
		out := dst[r*intermediate:][:intermediate]
		for j := range out {
			out[j] = scalarGeLUVal(in[j]) * in[j+intermediate]
		}
	}
}

func scalarGeGLURange(dst, src []float32, rows, intermediate int) (lo, hi float32) {
	stride := 2 * intermediate
	for r := range rows {
		in := src[r*stride:][:stride]
		out := dst[r*intermediate:][:intermediate]
		for j := range out {
			v := scalarGeLUVal(in[j]) * in[j+intermediate]
			out[j] = v
			if v < lo || v != v {
				lo = v
			}
			if v > hi || v != v {
				hi = v
			}
		}
	}
	return lo, hi
}

func scalarAddLayerNormRange(x, delta, dst, gain []float32, rows int) (lo, hi float32) {
	width := len(gain)
	invWidth := 1.0 / float64(width)
	for r := range rows {
		xr := x[r*width : (r+1)*width]
		dr := delta[r*width : (r+1)*width]
		out := dst[r*width : (r+1)*width]
		var sum float64
		for i := range width {
			v := xr[i] + dr[i]
			xr[i] = v
			sum += float64(v)
		}
		mean64 := sum * invWidth
		var sq float64
		for _, v := range xr {
			d := float64(v) - mean64
			sq += d * d
		}
		mean := float32(mean64)
		inv := float32(1.0 / math.Sqrt(sq*invWidth+1e-5))
		for i, v := range xr {
			y := (v - mean) * inv * gain[i]
			out[i] = y
			if y < lo || y != y {
				lo = y
			}
			if y > hi || y != y {
				hi = y
			}
		}
	}
	return lo, hi
}

func scalarSoftmax(x []float32) {
	if len(x) == 0 {
		return
	}
	peak := x[0]
	for _, v := range x[1:] {
		if v > peak {
			peak = v
		}
	}
	var sum float32
	for i, v := range x {
		e := float32(math.Exp(float64(v - peak)))
		x[i] = e
		sum += e
	}
	scale := 1 / sum
	for i := range x {
		x[i] *= scale
	}
}

func scalarLayerNorm(dst, src, gain, bias []float32, rows int) {
	width := len(gain)
	invWidth := 1.0 / float64(width)
	for r := range rows {
		row := src[r*width:][:width]
		out := dst[r*width:][:width]
		var sum float64
		for _, v := range row {
			sum += float64(v)
		}
		mean64 := sum * invWidth
		var sq float64
		for _, v := range row {
			d := float64(v) - mean64
			sq += d * d
		}
		mean := float32(mean64)
		inv := float32(1.0 / math.Sqrt(sq*invWidth+1e-5))
		if bias != nil {
			for i, v := range row {
				out[i] = (v-mean)*inv*gain[i] + bias[i]
			}
		} else {
			for i, v := range row {
				out[i] = (v - mean) * inv * gain[i]
			}
		}
	}
}

func scalarLayerNormRange(dst, src, gain []float32, rows int) (lo, hi float32) {
	width := len(gain)
	invWidth := 1.0 / float64(width)
	for r := range rows {
		row := src[r*width:][:width]
		out := dst[r*width:][:width]
		var sum float64
		for _, v := range row {
			sum += float64(v)
		}
		mean64 := sum * invWidth
		var sq float64
		for _, v := range row {
			d := float64(v) - mean64
			sq += d * d
		}
		mean := float32(mean64)
		inv := float32(1.0 / math.Sqrt(sq*invWidth+1e-5))
		for i, v := range row {
			y := (v - mean) * inv * gain[i]
			out[i] = y
			if y < lo || y != y {
				lo = y
			}
			if y > hi || y != y {
				hi = y
			}
		}
	}
	return lo, hi
}

func scalarAdd(dst, src []float32) {
	for i, v := range src {
		dst[i] += v
	}
}

func scalarAddScaled(dst, src []float32, scale float32) {
	for i, v := range src {
		dst[i] += scale * v
	}
}

func scalarRoPE(dst, src, rot []float32) {
	const half = 32
	for j := range half {
		a, b := src[j], src[j+half]
		cos, sin := rot[j], rot[j+half]
		dst[j] = a*cos - b*sin
		dst[j+half] = b*cos + a*sin
	}
}
