package encoder

import (
	"context"
	"math"
	"sync/atomic"

	"github.com/nmeilick/go-lacuna/internal/matrix"
)

const numHeads = hidden / headSize

// The export shares rotary frequencies across all layers. Pre-fold the
// 1/(2*sqrt(2)) attention scale into cos and sin once at Open time so every
// RoPE step avoids two extra multiplications per dimension.
func (m *Model) initRotation() {
	const half = headSize / 2
	const factor = float32(1 / (2 * math.Sqrt2))
	for i := range half {
		freq := 1 / float32(math.Pow(160000, float64(i)/half))
		for pos := range maxTokens {
			sin, cos := math.Sincos(float64(float32(pos) * freq))
			m.rotation[pos*headSize+i] = float32(cos) * factor
			m.rotation[pos*headSize+i+half] = float32(sin) * factor
		}
	}
}

// attendPacked runs L1-tiled multi-query FP32 attention across all packed
// windows and all 12 heads dynamically on pool. When a single long window
// runs on > 12 workers, each head splits its queries into chunks so all cores
// stay busy instead of leaving cores idle behind 12 heads.
func (m *Model) attendPacked(ctx context.Context, pool *matrix.Pool, sc *Scratch, dst, qkv []float32, offsets []int, global bool) error {
	radius := 64
	if global {
		radius = 0
	}
	numWin := len(offsets) - 1
	workers := pool.Workers()

	if numWin == 1 && workers > numHeads && offsets[1] >= 128 {
		n := offsets[1]
		kvStride := matrix.HeadKVSize(n)
		sc.attnKV = resizeSlice(sc.attnKV, numHeads*kvStride)
		sc.ensureAttnWorkers(workers)
		// Phase 1: pack K and V for all 12 heads in parallel.
		pool.Parallel(numHeads, func(_, h int) {
			matrix.PackQKVHead(sc.attnKV[h*kvStride:(h+1)*kvStride], qkv, m.rotation[:], n, hidden, h*headSize)
		})
		if err := ctx.Err(); err != nil {
			return err
		}
		// Phase 2: split each head across 4 query stripes (48 tasks across 16 cores).
		const splits = 4
		qStep := ((n/splits + 5) / 6) * 6
		if qStep < 12 {
			qStep = 12
		}
		nStripes := (n + qStep - 1) / qStep
		nTasks := numHeads * nStripes
		var canceled atomic.Bool
		pool.Parallel(nTasks, func(worker, task int) {
			if canceled.Load() {
				return
			}
			h := task / nStripes
			s := task % nStripes
			q0 := s * qStep
			q1 := min(q0+qStep, n)
			matrix.AttendQKVHeadRange(dst, qkv, m.rotation[:], sc.attnKV[h*kvStride:(h+1)*kvStride], &sc.attnWork[worker], n, hidden, h*headSize, radius, q0, q1)
			if ctx.Err() != nil {
				canceled.Store(true)
			}
		})
		return ctx.Err()
	}

	nTasks := numWin * numHeads
	sc.ensureAttnWorkers(workers)

	var canceled atomic.Bool
	runTask := func(worker, task int) {
		if canceled.Load() {
			return
		}
		w := task / numHeads
		h := task % numHeads
		r0, r1 := offsets[w], offsets[w+1]
		n := r1 - r0
		if n == 0 {
			return
		}
		sc.attnScratch[worker] = matrix.AttendQKVHead(
			dst[r0*hidden:r1*hidden],
			qkv[r0*3*hidden:r1*3*hidden],
			m.rotation[:],
			sc.attnScratch[worker],
			&sc.attnWork[worker],
			n,
			hidden,
			h*headSize,
			radius,
		)
		if l := len(sc.attnScratch[worker]); l > sc.attnScratchPeak[worker] {
			sc.attnScratchPeak[worker] = l
		}
		if ctx.Err() != nil {
			canceled.Store(true)
		}
	}

	if pool != nil && workers > 1 && nTasks > 1 {
		pool.Parallel(nTasks, runTask)
	} else {
		for task := range nTasks {
			if err := ctx.Err(); err != nil {
				return err
			}
			runTask(0, task)
		}
	}
	return ctx.Err()
}
