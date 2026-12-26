// Package matrix computes the dense projections, attention kernels, and
// vectorized elementwise primitives used by the Lacuna encoder across
// AVX-512, Intel AVX-VNNI, AVX2+FMA, ARM64 I8MM/DotProd/NEON, and pure Go.
package matrix

import (
	"context"
	"encoding/binary"
	"math"
	"sync/atomic"
)

// Matrix is an immutable, packed projection shared by all requests.
type Matrix struct {
	in, out, paddedOut int
	quantized          bool
	safeU8S8           bool
	b                  backend

	packedInt8  []int8
	sums        []int32
	scales      []float32
	packedFloat []float32
}

type rowSeg struct{ w, r0, r1 int }
type stripDesc struct{ seg0, seg1 int }

// Workspace holds reusable temporary activation buffers for one inference pass.
// Call Clear when retiring a workspace to avoid retaining activation residue.
type Workspace struct {
	q         []byte
	winScales []float32
	winZeros  []int32
	qPeak     int
	winPeak   int
	segs      []rowSeg
	strips    []stripDesc
}

// Clear zeroes the full capacity of all retained buffers.
func (s *Workspace) Clear() {
	if s == nil {
		return
	}
	clear(s.q[:cap(s.q)])
	clear(s.winScales[:cap(s.winScales)])
	clear(s.winZeros[:cap(s.winZeros)])
	clear(s.segs[:cap(s.segs)])
	clear(s.strips[:cap(s.strips)])
	s.qPeak, s.winPeak = 0, 0
}

// ClearActive zeroes up to the peak slice lengths touched during the latest
// batch, then resets len and peak to 0 so small requests never re-zero unused
// tail capacity from earlier larger batches while leaving zero intra-batch residue.
func (s *Workspace) ClearActive() {
	if s == nil {
		return
	}
	if n := min(max(len(s.q), s.qPeak), cap(s.q)); n > 0 {
		clear(s.q[:n])
	}
	s.q = s.q[:0]
	s.qPeak = 0
	if n := min(max(len(s.winScales), s.winPeak), cap(s.winScales)); n > 0 {
		clear(s.winScales[:n])
	}
	if n := min(max(len(s.winZeros), s.winPeak), cap(s.winZeros)); n > 0 {
		clear(s.winZeros[:n])
	}
	s.winScales = s.winScales[:0]
	s.winZeros = s.winZeros[:0]
	s.winPeak = 0
}

// In returns the input feature width.
func (m *Matrix) In() int { return m.in }

// Out returns the output feature width.
func (m *Matrix) Out() int { return m.out }

// Int8 builds a quantized projection from a row-major [in,out] signed weight
// tensor with zero point 0 and one scale per output channel.
func Int8(in, out int, weights []int8, scales []float32) *Matrix {
	if in <= 0 || in > 65535 || out <= 0 || len(weights)%in != 0 || len(weights)/in != out || len(scales) != out {
		panic("matrix: invalid quantized projection")
	}
	raw := make([]byte, len(weights))
	for i, w := range weights {
		raw[i] = byte(w)
	}
	return Int8Bytes(in, out, raw, scales)
}

// Int8Bytes builds a quantized projection directly from row-major [in,out]
// two's-complement signed int8 bytes without an intermediate []int8 copy.
func Int8Bytes(in, out int, weights []byte, scales []float32) *Matrix {
	if in <= 0 || in > 65535 || out <= 0 || len(weights)%in != 0 || len(weights)/in != out || len(scales) != out {
		panic("matrix: invalid quantized projection")
	}
	b := activeBackend
	safeU8S8 := true
	sumsRaw := make([]int32, out)
	for i := 0; i < len(weights); i += out {
		row := weights[i : i+out]
		for j, ub := range row {
			w := int8(ub)
			if w < -64 || w > 64 {
				safeU8S8 = false
			}
			sumsRaw[j] += int32(w)
		}
	}

	m := &Matrix{
		in:        in,
		out:       out,
		paddedOut: out,
		quantized: true,
		safeU8S8:  safeU8S8,
		b:         b,
	}

	if b.packInt8 != nil && in%4 == 0 {
		packed, padded := b.packInt8(in, out, weights, safeU8S8)
		m.packedInt8 = packed
		m.paddedOut = padded
		m.sums = make([]int32, padded)
		copy(m.sums, sumsRaw)
		m.scales = make([]float32, padded)
		copy(m.scales, scales)
	} else {
		m.b = scalarBackend()
		w := make([]int8, len(weights))
		for i, ub := range weights {
			w[i] = int8(ub)
		}
		m.packedInt8 = w
		m.sums = sumsRaw
		m.scales = append([]float32(nil), scales...)
	}
	return m
}

// Float builds a floating-point projection from a row-major [in,out] tensor.
func Float(in, out int, weights []float32) *Matrix {
	if in <= 0 || out <= 0 || len(weights)%in != 0 || len(weights)/in != out {
		panic("matrix: invalid floating-point projection")
	}
	b := activeBackend
	m := &Matrix{
		in:        in,
		out:       out,
		paddedOut: out,
		b:         b,
	}
	if b.packFloat != nil {
		pf, padded := b.packFloat(in, out, weights)
		m.paddedOut = padded
		m.packedFloat = pf
	} else {
		m.b = scalarBackend()
		m.packedFloat = append([]float32(nil), weights...)
	}
	return m
}

// FloatBytes builds a floating-point projection directly from little-endian
// IEEE-754 float32 bytes.
func FloatBytes(in, out int, rawLE []byte) *Matrix {
	if in <= 0 || out <= 0 || len(rawLE) != 4*in*out {
		panic("matrix: invalid floating-point projection")
	}
	w := make([]float32, in*out)
	for i := range w {
		w[i] = math.Float32frombits(binary.LittleEndian.Uint32(rawLE[i*4:]))
	}
	return Float(in, out, w)
}

// Mul overwrites dst with x * m for a single unpadded sequence.
func (s *Workspace) Mul(ctx context.Context, m *Matrix, dst, x []float32) error {
	return s.MulPacked(ctx, nil, m, dst, x, nil)
}

// MulPacked overwrites dst with x * m across one or more packed windows whose
// row boundaries are given by offsets (offsets[0]=0, offsets[K]=rows). When
// offsets is nil, all rows form a single window. Each window is quantized
// independently so outputs are bit-identical to standalone single-window calls.
func (s *Workspace) MulPacked(ctx context.Context, pool *Pool, m *Matrix, dst, x []float32, offsets []int) error {
	return s.MulPackedRange(ctx, pool, m, dst, x, offsets, nil, nil)
}

// MulPackedRange is like MulPacked, accepting precomputed per-window [lo, hi]
// ranges (e.g. from LayerNormWindows) to skip the activation extrema scan.
func (s *Workspace) MulPackedRange(ctx context.Context, pool *Pool, m *Matrix, dst, x []float32, offsets []int, winLo, winHi []float32) error {
	if len(x)%m.in != 0 || len(dst)%m.out != 0 || len(x)/m.in != len(dst)/m.out {
		panic("matrix: mismatched activation dimensions")
	}
	if err := ctx.Err(); err != nil || len(x) == 0 {
		return err
	}
	rows := len(x) / m.in
	var singleOff [2]int
	if len(offsets) < 2 {
		singleOff[0], singleOff[1] = 0, rows
		offsets = singleOff[:]
	}
	if m.quantized {
		return s.mulInt8(ctx, pool, m, dst, x, offsets, winLo, winHi)
	}
	return s.mulFloat(ctx, pool, m, dst, x, rows)
}

func (s *Workspace) mulInt8(ctx context.Context, pool *Pool, m *Matrix, dst, x []float32, offsets []int, winLo, winHi []float32) error {
	b := m.b
	numWin := len(offsets) - 1
	s.q = resize(s.q, len(x))
	s.qPeak = max(s.qPeak, len(x))
	s.winScales = resize(s.winScales, numWin)
	s.winZeros = resize(s.winZeros, numWin)
	s.winPeak = max(s.winPeak, numWin)
	xorMask := b.quantXor
	workers := pool.Workers()

	// Quantize each window independently so multi-window packing is bit-identical
	// to standalone single-window evaluation.
	if numWin == 1 {
		r0, r1 := offsets[0], offsets[1]
		nRows := r1 - r0
		if nRows > 0 {
			xs := x[r0*m.in : r1*m.in]
			qs := s.q[r0*m.in : r1*m.in]
			var lo, hi float32
			if winLo != nil && winHi != nil {
				lo, hi = winLo[0], winHi[0]
			} else if pool != nil && workers > 1 && nRows >= 48 {
				chunk := max(16, (nRows+min(workers, 64)-1)/min(workers, 64))
				nChunks := (nRows + chunk - 1) / chunk
				var pLo, pHi [64]float32
				pool.Parallel(nChunks, func(_, c int) {
					c0 := c * chunk
					c1 := min(c0+chunk, nRows)
					pLo[c], pHi[c] = b.rangeSlice(xs[c0*m.in : c1*m.in])
				})
				for c := range nChunks {
					if pLo[c] < lo || pLo[c] != pLo[c] {
						lo = pLo[c]
					}
					if pHi[c] > hi || pHi[c] != pHi[c] {
						hi = pHi[c]
					}
				}
			} else {
				lo, hi = b.rangeSlice(xs)
			}
			if lo > 0 {
				lo = 0
			}
			if hi < 0 {
				hi = 0
			}
			sc, zp := quantizationRange(lo, hi)
			if pool != nil && workers > 1 && nRows >= 48 {
				chunk := max(16, (nRows+workers-1)/workers)
				nChunks := (nRows + chunk - 1) / chunk
				pool.Parallel(nChunks, func(_, c int) {
					c0 := c * chunk
					c1 := min(c0+chunk, nRows)
					b.quantizeScale(qs[c0*m.in:c1*m.in], xs[c0*m.in:c1*m.in], sc, zp, xorMask)
				})
			} else {
				b.quantizeScale(qs, xs, sc, zp, xorMask)
			}
			s.winScales[0] = sc
			if xorMask != 0 {
				s.winZeros[0] = 128 - zp
			} else {
				s.winZeros[0] = -zp
			}
		}
	} else {
		var qLo, qHi []float32
		if winLo == nil || winHi == nil {
			qLo = make([]float32, numWin)
			qHi = make([]float32, numWin)
			runWindowChunks(pool, offsets, qLo, qHi, func(r0, r1 int) (float32, float32) {
				return b.rangeSlice(x[r0*m.in : r1*m.in])
			})
		} else {
			qLo, qHi = winLo, winHi
		}
		for w := range numWin {
			lo, hi := qLo[w], qHi[w]
			if lo > 0 {
				lo = 0
			}
			if hi < 0 {
				hi = 0
			}
			sc, zp := quantizationRange(lo, hi)
			s.winScales[w] = sc
			s.winZeros[w] = zp
		}
		// Quantize in parallel chunks across all windows.
		chunks := buildWindowChunks(offsets, workers)
		if pool != nil && workers > 1 && len(chunks) > 1 {
			pool.Parallel(len(chunks), func(_, c int) {
				ch := chunks[c]
				b.quantizeScale(s.q[ch.r0*m.in:ch.r1*m.in], x[ch.r0*m.in:ch.r1*m.in], s.winScales[ch.w], s.winZeros[ch.w], xorMask)
			})
		} else {
			for _, ch := range chunks {
				b.quantizeScale(s.q[ch.r0*m.in:ch.r1*m.in], x[ch.r0*m.in:ch.r1*m.in], s.winScales[ch.w], s.winZeros[ch.w], xorMask)
			}
		}
		for w := range numWin {
			zp := s.winZeros[w]
			if xorMask != 0 {
				s.winZeros[w] = 128 - zp
			} else {
				s.winZeros[w] = -zp
			}
		}
	}

	if b.intTile == nil {
		return scalarInt8Packed(ctx, dst, s.q, m.packedInt8, m.in, m.out, m.sums, m.scales, offsets, s.winScales, s.winZeros)
	}

	colTile := b.intCols
	rowTile := b.intRows
	nColTiles := m.paddedOut / colTile
	groups := m.in / 4

	totalRows := offsets[numWin]
	mBlock := chooseRowBlock(totalRows, nColTiles, workers, rowTile)

	segs := s.segs[:0]
	for w := range numWin {
		wStart, wEnd := offsets[w], offsets[w+1]
		for r0 := wStart; r0 < wEnd; r0 += mBlock {
			segs = append(segs, rowSeg{w: w, r0: r0, r1: min(r0+mBlock, wEnd)})
		}
	}
	s.segs = segs

	strips := s.strips[:0]
	for i := 0; i < len(segs); {
		j := i + 1
		acc := segs[i].r1 - segs[i].r0
		for j < len(segs) && acc+(segs[j].r1-segs[j].r0) <= mBlock {
			acc += segs[j].r1 - segs[j].r0
			j++
		}
		strips = append(strips, stripDesc{seg0: i, seg1: j})
		i = j
	}
	s.strips = strips
	nStrips := len(strips)
	nTasks := nColTiles * nStrips

	// Zero-allocation inline path when running on a single worker.
	if pool == nil || workers <= 1 || nTasks <= 1 {
		for idx := range nTasks {
			if err := ctx.Err(); err != nil {
				return err
			}
			jt := idx / nStrips
			st := strips[idx%nStrips]
			j := jt * colTile
			remCols := min(colTile, m.out-j)
			wPtr := &m.packedInt8[j*m.in]
			sumsPtr := &m.sums[j]
			scalesPtr := &m.scales[j]
			for si := st.seg0; si < st.seg1; si++ {
				seg := segs[si]
				negZero := s.winZeros[seg.w]
				xScale := s.winScales[seg.w]
				for i := seg.r0; i < seg.r1; i += rowTile {
					nRows := min(rowTile, seg.r1-i)
					b.intTile(&dst[i*m.out+j], &s.q[i*m.in], wPtr, groups, m.out, nRows, sumsPtr, scalesPtr, negZero, xScale, remCols, m.safeU8S8)
				}
			}
		}
		return ctx.Err()
	}

	var canceled atomic.Bool
	pool.Parallel(nTasks, func(_, idx int) {
		if canceled.Load() {
			return
		}
		jt := idx / nStrips
		st := strips[idx%nStrips]
		j := jt * colTile
		remCols := min(colTile, m.out-j)
		wPtr := &m.packedInt8[j*m.in]
		sumsPtr := &m.sums[j]
		scalesPtr := &m.scales[j]
		for si := st.seg0; si < st.seg1; si++ {
			seg := segs[si]
			negZero := s.winZeros[seg.w]
			xScale := s.winScales[seg.w]
			for i := seg.r0; i < seg.r1; i += rowTile {
				nRows := min(rowTile, seg.r1-i)
				b.intTile(&dst[i*m.out+j], &s.q[i*m.in], wPtr, groups, m.out, nRows, sumsPtr, scalesPtr, negZero, xScale, remCols, m.safeU8S8)
			}
		}
		if ctx.Err() != nil {
			canceled.Store(true)
		}
	})
	return ctx.Err()
}

func (s *Workspace) mulFloat(ctx context.Context, pool *Pool, m *Matrix, dst, x []float32, rows int) error {
	b := m.b
	if b.floatTile == nil {
		return scalarFloatLoop(ctx, dst, x, m.packedFloat, m.in, m.out)
	}
	colTile := b.floatCols
	rowTile := b.floatRows
	nColTiles := m.paddedOut / colTile
	workers := pool.Workers()
	mBlock := chooseRowBlock(rows, nColTiles, workers, rowTile)
	nRowBlocks := (rows + mBlock - 1) / mBlock
	nTasks := nRowBlocks * nColTiles

	if pool == nil || workers <= 1 || nTasks <= 1 {
		for idx := range nTasks {
			if err := ctx.Err(); err != nil {
				return err
			}
			jt := idx / nRowBlocks
			rb := idx % nRowBlocks
			r0 := rb * mBlock
			r1 := min(r0+mBlock, rows)
			j := jt * colTile
			remCols := min(colTile, m.out-j)
			wPtr := &m.packedFloat[j*m.in]
			for i := r0; i < r1; i += rowTile {
				nRows := min(rowTile, r1-i)
				b.floatTile(&dst[i*m.out+j], &x[i*m.in], wPtr, m.in, m.out, nRows, remCols)
			}
		}
		return ctx.Err()
	}

	var canceled atomic.Bool
	pool.Parallel(nTasks, func(_, idx int) {
		if canceled.Load() {
			return
		}
		jt := idx / nRowBlocks
		rb := idx % nRowBlocks
		r0 := rb * mBlock
		r1 := min(r0+mBlock, rows)
		j := jt * colTile
		remCols := min(colTile, m.out-j)
		wPtr := &m.packedFloat[j*m.in]
		for i := r0; i < r1; i += rowTile {
			nRows := min(rowTile, r1-i)
			b.floatTile(&dst[i*m.out+j], &x[i*m.in], wPtr, m.in, m.out, nRows, remCols)
		}
		if ctx.Err() != nil {
			canceled.Store(true)
		}
	})
	return ctx.Err()
}

func chooseRowBlock(rows, nColTiles, workers, rowTile int) int {
	maxBlock := (192 / rowTile) * rowTile
	if maxBlock < rowTile {
		maxBlock = rowTile
	}
	if workers <= 1 {
		return maxBlock
	}
	targetRowBlocks := max(1, (workers*6+nColTiles-1)/nColTiles)
	block := (rows + targetRowBlocks - 1) / targetRowBlocks
	block = ((block + rowTile - 1) / rowTile) * rowTile
	return min(max(block, rowTile), maxBlock)
}

func resize[T any](buf []T, n int) []T {
	if n > cap(buf) {
		if cap(buf) > 0 {
			clear(buf[:cap(buf)])
		}
		return make([]T, n)
	}
	return buf[:n]
}

func scalarInt8Packed(ctx context.Context, dst []float32, x []byte, weights []int8, in, out int, sums []int32, scales []float32, offsets []int, winScales []float32, winZeros []int32) error {
	for w := range len(offsets) - 1 {
		r0, r1 := offsets[w], offsets[w+1]
		negZero := winZeros[w]
		xScale := winScales[w]
		for r := r0; r < r1; r++ {
			if r%16 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			xr := x[r*in : (r+1)*in]
			dr := dst[r*out : (r+1)*out]
			for j := 0; j < out; j += 64 {
				var acc [64]int32
				n := min(64, out-j)
				for k, v := range xr {
					base := k*out + j
					for i, wt := range weights[base : base+n] {
						acc[i] += int32(v) * int32(wt)
					}
				}
				for i, v := range acc[:n] {
					dr[j+i] = float32(v+negZero*sums[j+i]) * (xScale * scales[j+i])
				}
			}
		}
	}
	return ctx.Err()
}

func scalarFloatLoop(ctx context.Context, dst, x, weights []float32, in, out int) error {
	rows := len(x) / in
	for r := range rows {
		if r%16 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		xr := x[r*in : (r+1)*in]
		dr := dst[r*out : (r+1)*out]
		clear(dr)
		for k, v := range xr {
			for i, w := range weights[k*out : (k+1)*out] {
				dr[i] += v * w
			}
		}
	}
	return ctx.Err()
}

func quantizationRange(lo, hi float32) (float32, int32) {
	scale := (hi - lo) / 255
	if scale == 0 {
		scale = 1
	}
	return scale, int32(math.RoundToEven(float64(-lo / scale)))
}

// buildWindowChunks splits packed windows into balanced row chunks without fixed
// upper bounds so arbitrary worker and window counts cannot overflow.
func buildWindowChunks(offsets []int, workers int) []rowSeg {
	numWin := len(offsets) - 1
	if numWin <= 0 {
		return nil
	}
	splits := 1
	if workers > 1 && numWin < workers*2 {
		splits = max(1, (workers*2+numWin-1)/numWin)
	}
	chunks := make([]rowSeg, 0, numWin*splits)
	for w := range numWin {
		r0, r1 := offsets[w], offsets[w+1]
		nRows := r1 - r0
		if nRows <= 0 {
			continue
		}
		if splits == 1 || nRows <= 48 {
			chunks = append(chunks, rowSeg{w: w, r0: r0, r1: r1})
			continue
		}
		step := max(16, (nRows+splits-1)/splits)
		for c0 := r0; c0 < r1; c0 += step {
			chunks = append(chunks, rowSeg{w: w, r0: c0, r1: min(c0+step, r1)})
		}
	}
	return chunks
}

// runWindowChunks runs fn(r0, r1) across all packed windows in balanced chunks
// and reduces per-window [lo, hi] extrema into loOut and hiOut when non-nil.
func runWindowChunks(pool *Pool, offsets []int, loOut, hiOut []float32, fn func(r0, r1 int) (float32, float32)) {
	numWin := len(offsets) - 1
	if numWin <= 0 {
		return
	}
	workers := pool.Workers()
	if pool == nil || workers <= 1 {
		for w := range numWin {
			r0, r1 := offsets[w], offsets[w+1]
			var lo, hi float32
			if r0 < r1 {
				lo, hi = fn(r0, r1)
			}
			if loOut != nil {
				loOut[w], hiOut[w] = lo, hi
			}
		}
		return
	}
	chunks := buildWindowChunks(offsets, workers)
	if len(chunks) == 0 {
		for w := range numWin {
			if loOut != nil {
				loOut[w], hiOut[w] = 0, 0
			}
		}
		return
	}
	if len(chunks) == 1 {
		lo, hi := fn(chunks[0].r0, chunks[0].r1)
		if loOut != nil {
			for w := range numWin {
				loOut[w], hiOut[w] = 0, 0
			}
			loOut[chunks[0].w], hiOut[chunks[0].w] = lo, hi
		}
		return
	}
	pLo := make([]float32, len(chunks))
	pHi := make([]float32, len(chunks))
	pool.Parallel(len(chunks), func(_, c int) {
		ch := chunks[c]
		pLo[c], pHi[c] = fn(ch.r0, ch.r1)
	})
	if loOut != nil {
		for w := range numWin {
			loOut[w], hiOut[w] = 0, 0
		}
		for c, ch := range chunks {
			if pLo[c] < loOut[ch.w] || pLo[c] != pLo[c] {
				loOut[ch.w] = pLo[c]
			}
			if pHi[c] > hiOut[ch.w] || pHi[c] != pHi[c] {
				hiOut[ch.w] = pHi[c]
			}
		}
	}
}

// Exported SIMD elementwise and normalization helpers.

// GeLU applies exact-erf GeLU in place using the active SIMD backend.
func GeLU(x []float32) {
	if len(x) == 0 {
		return
	}
	activeBackend.gelu(x)
}

// GeGLU computes dst[r*intermediate+j] = gelu(src[r*2*intermediate+j]) * src[r*2*intermediate+intermediate+j]
// across rows, optionally parallelized over pool.
func GeGLU(pool *Pool, dst, src []float32, rows, intermediate int) {
	if rows <= 0 || intermediate <= 0 {
		return
	}
	b := activeBackend
	workers := pool.Workers()
	if pool != nil && workers > 1 && rows >= 48 {
		chunk := max(8, (rows+workers*2-1)/(workers*2))
		nChunks := (rows + chunk - 1) / chunk
		pool.Parallel(nChunks, func(_, c int) {
			r0 := c * chunk
			r1 := min(r0+chunk, rows)
			b.geglu(dst[r0*intermediate:r1*intermediate], src[r0*2*intermediate:r1*2*intermediate], r1-r0, intermediate)
		})
		return
	}
	b.geglu(dst, src, rows, intermediate)
}

// GeGLUWindows computes GeGLU across packed windows and returns each window's
// [lo, hi] extrema so a subsequent quantized down projection skips range16/8.
func GeGLUWindows(pool *Pool, dst, src []float32, intermediate int, offsets []int, loOut, hiOut []float32) {
	if intermediate <= 0 {
		return
	}
	b := activeBackend
	runWindowChunks(pool, offsets, loOut, hiOut, func(r0, r1 int) (float32, float32) {
		return b.gegluRange(dst[r0*intermediate:r1*intermediate], src[r0*2*intermediate:r1*2*intermediate], r1-r0, intermediate)
	})
}

// Softmax normalizes x in place using the active SIMD backend.
func Softmax(x []float32) {
	if len(x) == 0 {
		return
	}
	activeBackend.softmax(x)
}

// LayerNorm normalizes each row of width len(gain) with optional bias, optionally
// parallelized across pool. dst and src may alias.
func LayerNorm(pool *Pool, dst, src, gain, bias []float32) {
	width := len(gain)
	if width == 0 || len(src) == 0 {
		return
	}
	if len(src)%width != 0 || len(dst) != len(src) {
		panic("matrix: mismatched layer norm dimensions")
	}
	rows := len(src) / width
	b := activeBackend
	workers := pool.Workers()
	if pool != nil && workers > 1 && rows >= 48 {
		chunk := max(8, (rows+workers*2-1)/(workers*2))
		nChunks := (rows + chunk - 1) / chunk
		pool.Parallel(nChunks, func(_, c int) {
			r0 := c * chunk
			r1 := min(r0+chunk, rows)
			b.layerNorm(dst[r0*width:r1*width], src[r0*width:r1*width], gain, bias, r1-r0)
		})
		return
	}
	b.layerNorm(dst, src, gain, bias, rows)
}

// LayerNormWindows normalizes all packed windows and returns each window's
// [lo, hi] extrema so a subsequent INT8 projection can skip its range scan.
func LayerNormWindows(pool *Pool, dst, src, gain []float32, offsets []int, loOut, hiOut []float32) {
	width := len(gain)
	if width == 0 {
		return
	}
	b := activeBackend
	runWindowChunks(pool, offsets, loOut, hiOut, func(r0, r1 int) (float32, float32) {
		return b.layerNormRange(dst[r0*width:r1*width], src[r0*width:r1*width], gain, r1-r0)
	})
}

// AddLayerNormWindows fuses residual addition x += delta with LayerNorm(dst, x, gain)
// and per-window [lo, hi] extrema tracking in a single barrier and memory pass.
func AddLayerNormWindows(pool *Pool, x, delta, dst, gain []float32, offsets []int, loOut, hiOut []float32) {
	width := len(gain)
	if width == 0 {
		return
	}
	b := activeBackend
	runWindowChunks(pool, offsets, loOut, hiOut, func(r0, r1 int) (float32, float32) {
		return b.addLayerNormRange(x[r0*width:r1*width], delta[r0*width:r1*width], dst[r0*width:r1*width], gain, r1-r0)
	})
}

// Add adds src into dst elementwise, optionally parallelized across pool.
func Add(pool *Pool, dst, src []float32) {
	if len(src) == 0 {
		return
	}
	b := activeBackend
	workers := pool.Workers()
	if pool != nil && workers > 1 && len(src) >= 65536 {
		chunk := ((len(src)/workers + 63) &^ 63)
		if chunk < 4096 {
			chunk = 4096
		}
		nChunks := (len(src) + chunk - 1) / chunk
		pool.Parallel(nChunks, func(_, c int) {
			s0 := c * chunk
			s1 := min(s0+chunk, len(src))
			b.add(dst[s0:s1], src[s0:s1])
		})
		return
	}
	b.add(dst, src)
}

// AddScaled computes dst[i] += scale * src[i].
func AddScaled(dst, src []float32, scale float32) {
	if len(src) == 0 {
		return
	}
	activeBackend.addScaled(dst, src, scale)
}

// RoPE64 applies pre-scaled rotary embedding (half=32) to a 64-float vector.
func RoPE64(dst, src, rot []float32) {
	activeBackend.rope(dst, src, rot)
}
