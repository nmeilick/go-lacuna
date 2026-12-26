package matrix_test

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/nmeilick/go-lacuna/internal/matrix"
)

func almostEqual(a, b, rel, abs float32) bool {
	diff := float32(math.Abs(float64(a - b)))
	if diff <= abs {
		return true
	}
	scale := max(float32(math.Abs(float64(a))), float32(math.Abs(float64(b))))
	return diff <= rel*scale
}

// TestProjections exercises every SIMD tier supported on this host CPU across
// narrow, wide, unaligned, full-tile, tail-column, reduced-range ([-64, 64])
// and full-range ([-128, 127]) INT8 and FP32 projections.
func TestProjections(t *testing.T) {
	orig := matrix.ActiveTier()
	defer matrix.SetTier(orig)

	for _, tier := range matrix.SupportedTiers() {
		t.Run(tier.String(), func(t *testing.T) {
			matrix.SetTier(tier)
			var workspace matrix.Workspace
			shapes := [][2]int{{64, 128}, {64, 1}, {64, 21}, {13, 64}, {32, 4}, {7, 21}, {16, 65}}
			for _, shape := range shapes {
				k, n := shape[0], shape[1]
				for _, reduced := range []bool{true, false} {
					w := make([]int8, k*n)
					f := make([]float32, k*n)
					scales := make([]float32, n)
					for i := range w {
						if reduced {
							w[i] = int8((i*137+i/n*71)%129 - 64) // strictly in [-64, 64]
						} else {
							w[i] = int8(i*137 + i/n*71) // full [-128, 127]
						}
						f[i] = float32(w[i]) / 113
					}
					for i := range scales {
						scales[i] = float32(i+1) / 128
					}
					quantized := matrix.Int8(k, n, w, scales)
					floating := matrix.Float(k, n, f)
					for rows := 1; rows <= 12; rows++ {
						x := make([]float32, rows*k+1)[1:]
						for i := range x {
							x[i] = float32((83*i+i/k*97)%500-192) / 4
						}
						x[0], x[1] = -49.5, 78
						got := make([]float32, rows*n+2)
						got[0], got[len(got)-1] = 1, 1
						for _, m := range []*matrix.Matrix{quantized, floating} {
							if err := workspace.Mul(t.Context(), m, got[1:len(got)-1], x); err != nil {
								t.Fatal(err)
							}
							if got[0] != 1 || got[len(got)-1] != 1 {
								t.Fatal("output overwritten")
							}
							for i, v := range got[1 : len(got)-1] {
								row, col := i/n, i%n
								var want float32
								for j, a := range x[row*k : (row+1)*k] {
									if m == quantized {
										want += float32(math.RoundToEven(float64(2*a))) * float32(w[j*n+col])
									} else {
										want += a * f[j*n+col]
									}
								}
								if m == quantized {
									want *= .5 * scales[col]
									if v != want {
										t.Fatalf("tier=%s reduced=%t rows=%d shape=%v row=%d col=%d got %v want %v", tier, reduced, rows, shape, row, col, v, want)
									}
								} else {
									if !almostEqual(v, want, 1e-4, 1e-4) {
										t.Fatalf("tier=%s float rows=%d shape=%v row=%d col=%d got %v want %v", tier, rows, shape, row, col, v, want)
									}
								}
							}
						}
					}
				}
			}
		})
	}
}

// TestMulPackedInvariance checks that ragged multi-window execution across
// multiple workers produces bit-identical results to standalone single-window calls.
func TestMulPackedInvariance(t *testing.T) {
	orig := matrix.ActiveTier()
	defer matrix.SetTier(orig)

	const k, n = 128, 192
	w := make([]int8, k*n)
	scales := make([]float32, n)
	for i := range w {
		w[i] = int8((i*73+i/n*31)%129 - 64)
	}
	for i := range scales {
		scales[i] = float32(i+3) / 256
	}
	lengths := []int{7, 19, 3, 25, 11}
	offsets := make([]int, len(lengths)+1)
	for i, l := range lengths {
		offsets[i+1] = offsets[i] + l
	}
	totalRows := offsets[len(lengths)]
	x := make([]float32, totalRows*k)
	for wi := range lengths {
		scale := float32(wi+1) * 0.7
		for r := offsets[wi]; r < offsets[wi+1]; r++ {
			for c := range k {
				x[r*k+c] = scale * float32(((r*97+c*13)%211)-105) / 16
			}
		}
	}

	pool := matrix.NewPool(4)
	defer pool.Close()

	for _, tier := range matrix.SupportedTiers() {
		t.Run(tier.String(), func(t *testing.T) {
			matrix.SetTier(tier)
			m := matrix.Int8(k, n, w, scales)
			var wsSingle, wsPacked matrix.Workspace

			want := make([]float32, totalRows*n)
			for wi := range lengths {
				r0, r1 := offsets[wi], offsets[wi+1]
				if err := wsSingle.Mul(t.Context(), m, want[r0*n:r1*n], x[r0*k:r1*k]); err != nil {
					t.Fatal(err)
				}
			}

			got := make([]float32, totalRows*n)
			pool.Begin()
			err := wsPacked.MulPacked(t.Context(), pool, m, got, x, offsets)
			pool.End()
			if err != nil {
				t.Fatal(err)
			}
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("tier=%s packed mismatch at %d: got %v want %v", tier, i, got[i], want[i])
				}
			}
		})
	}
}

func TestVectorPrimitives(t *testing.T) {
	orig := matrix.ActiveTier()
	defer matrix.SetTier(orig)

	for _, tier := range matrix.SupportedTiers() {
		t.Run(tier.String(), func(t *testing.T) {
			matrix.SetTier(tier)

			// 1. GeLU across [-20, 20] plus extremes and non-multiple-of-16 length.
			const nGelu = 4099
			in := make([]float32, nGelu)
			for i := range in {
				in[i] = -20 + 40*float32(i)/float32(nGelu-1)
			}
			in[0], in[1], in[2], in[3] = -100, -10, 0, 100
			got := append([]float32(nil), in...)
			matrix.GeLU(got)
			for i, x := range in {
				want := x * (1 + float32(math.Erf(float64(x/float32(math.Sqrt2))))) * 0.5
				if !almostEqual(got[i], want, 1e-5, 5e-7) {
					t.Fatalf("gelu(%v): got %v want %v", x, got[i], want)
				}
			}

			// 2. GeGLU
			const rows, inter = 5, 64
			src := make([]float32, rows*2*inter)
			for i := range src {
				src[i] = float32((i*37)%199-99) / 13
			}
			dst := make([]float32, rows*inter)
			matrix.GeGLU(nil, dst, src, rows, inter)
			for r := range rows {
				for j := range inter {
					g := src[r*2*inter+j]
					u := src[r*2*inter+inter+j]
					want := g * (1 + float32(math.Erf(float64(g/float32(math.Sqrt2))))) * 0.5 * u
					if !almostEqual(dst[r*inter+j], want, 1e-5, 2e-6) {
						t.Fatalf("geglu[%d,%d]: got %v want %v", r, j, dst[r*inter+j], want)
					}
				}
			}

			// 3. Softmax across odd and large lengths.
			for _, length := range []int{1, 7, 8, 15, 16, 17, 20, 129, 293, 512} {
				v := make([]float32, length)
				for i := range v {
					v[i] = float32((i*53)%101-50) * 0.4
				}
				if length > 5 {
					v[0] = -1000 // extreme underflow test
				}
				want := append([]float32(nil), v...)
				// Reference float64 softmax
				peak := want[0]
				for _, x := range want[1:] {
					if x > peak {
						peak = x
					}
				}
				var sum float64
				for i, x := range want {
					e := math.Exp(float64(x - peak))
					want[i] = float32(e)
					sum += e
				}
				for i := range want {
					want[i] /= float32(sum)
				}
				matrix.Softmax(v)
				var gotSum float32
				for i := range v {
					gotSum += v[i]
					if !almostEqual(v[i], want[i], 2e-6, 2e-6) {
						t.Fatalf("softmax len=%d [%d]: got %v want %v", length, i, v[i], want[i])
					}
				}
				if math.Abs(float64(gotSum-1)) > 1e-5 {
					t.Fatalf("softmax len=%d sum=%v", length, gotSum)
				}
			}

			// 4. LayerNorm + LayerNormWindows range tracking
			const lnRows, width = 7, 64
			lnSrc := make([]float32, lnRows*width)
			gain := make([]float32, width)
			bias := make([]float32, width)
			for i := range lnSrc {
				lnSrc[i] = float32((i*41)%127-63) / 7
			}
			for i := range width {
				gain[i] = 0.5 + float32(i)/64
				bias[i] = float32(i-32) / 100
			}
			lnDst := make([]float32, len(lnSrc))
			matrix.LayerNorm(nil, lnDst, lnSrc, gain, bias)
			for r := range lnRows {
				var sum float64
				for j := range width {
					sum += float64(lnSrc[r*width+j])
				}
				mean64 := sum / width
				var sq float64
				for j := range width {
					d := float64(lnSrc[r*width+j]) - mean64
					sq += d * d
				}
				mean := float32(mean64)
				inv := float32(1 / math.Sqrt(sq/width+1e-5))
				for j := range width {
					want := (lnSrc[r*width+j]-mean)*inv*gain[j] + bias[j]
					if !almostEqual(lnDst[r*width+j], want, 1e-5, 1e-5) {
						t.Fatalf("layernorm[%d,%d]: got %v want %v", r, j, lnDst[r*width+j], want)
					}
				}
			}

			// 4b. Extreme outlier channel (-3791 at dim 580 among 768 dims, matching
			// mmBERT deep-layer activations where 1-pass FP32 E[X^2]-E[X]^2 loses precision).
			const outWidth = 768
			outSrc := make([]float32, outWidth)
			outDelta := make([]float32, outWidth)
			outGain := make([]float32, outWidth)
			for j := range outWidth {
				outSrc[j] = float32((j*37)%101-50) * 0.05
				outDelta[j] = float32((j*19)%73-36) * 0.02
				outGain[j] = 0.75 + float32(j%17)*0.05
			}
			outSrc[580] = -3791.25
			outX := append([]float32(nil), outSrc...)
			outDst := make([]float32, outWidth)
			var outLo, outHi [1]float32
			matrix.AddLayerNormWindows(nil, outX, outDelta, outDst, outGain, []int{0, 1}, outLo[:], outHi[:])
			var oSum float64
			for j := range outWidth {
				oSum += float64(outSrc[j] + outDelta[j])
			}
			oMean64 := oSum / outWidth
			var oSq float64
			for j := range outWidth {
				d := float64(outSrc[j]+outDelta[j]) - oMean64
				oSq += d * d
			}
			oMean := float32(oMean64)
			oInv := float32(1 / math.Sqrt(oSq/outWidth+1e-5))
			for j := range outWidth {
				want := ((outSrc[j] + outDelta[j]) - oMean) * oInv * outGain[j]
				if !almostEqual(outDst[j], want, 1e-5, 1e-5) {
					t.Fatalf("outlier addLayerNorm[%d]: got %v want %v", j, outDst[j], want)
				}
			}

			var loOut, hiOut [2]float32
			matrix.LayerNormWindows(nil, lnDst, lnSrc, gain, []int{0, 3, lnRows}, loOut[:], hiOut[:])
			for wIdx, rng := range [][2]int{{0, 3}, {3, lnRows}} {
				var wantLo, wantHi float32
				for i := rng[0] * width; i < rng[1]*width; i++ {
					if lnDst[i] < wantLo {
						wantLo = lnDst[i]
					}
					if lnDst[i] > wantHi {
						wantHi = lnDst[i]
					}
				}
				if loOut[wIdx] != wantLo || hiOut[wIdx] != wantHi {
					t.Fatalf("LayerNormWindows[%d]: got [%v,%v] want [%v,%v]", wIdx, loOut[wIdx], hiOut[wIdx], wantLo, wantHi)
				}
			}

			// 5. RoPE64
			var rSrc, rRot, rDst [64]float32
			for i := range 64 {
				rSrc[i] = float32(i-31) * 0.13
				rRot[i] = float32(math.Sin(float64(i+1))) * 0.35
			}
			matrix.RoPE64(rDst[:], rSrc[:], rRot[:])
			for j := range 32 {
				wantA := rSrc[j]*rRot[j] - rSrc[j+32]*rRot[j+32]
				wantB := rSrc[j+32]*rRot[j] + rSrc[j]*rRot[j+32]
				if !almostEqual(rDst[j], wantA, 1e-5, 1e-6) || !almostEqual(rDst[j+32], wantB, 1e-5, 1e-6) {
					t.Fatalf("rope[%d]: got (%v,%v) want (%v,%v)", j, rDst[j], rDst[j+32], wantA, wantB)
				}
			}
		})
	}
}

func TestAttentionWindows(t *testing.T) {
	orig := matrix.ActiveTier()
	defer matrix.SetTier(orig)

	const stride = 137
	var q [64]float32
	var keys, values [stride * 64]float32
	for i := range q {
		q[i] = float32(i-32) / 17
	}
	for i := range keys {
		keys[i] = float32(i*97%139-69) / 13
		values[i] = float32(i*47%193-96) / 29
	}
	for _, tier := range matrix.SupportedTiers() {
		t.Run(tier.String(), func(t *testing.T) {
			matrix.SetTier(tier)
			for n := 1; n <= stride; n++ {
				lo := stride - n
				scores := make([]float32, n+1)
				scores[n] = 79
				matrix.Scores64(scores[:n], q[:], keys[lo:], stride)
				if scores[n] != 79 {
					t.Fatalf("%d: score past end", n)
				}
				var got, want [64]float32
				matrix.Pool64(got[:], scores[:n], values[lo*64:])
				for i, s := range scores[:n] {
					var dot float32
					for j, v := range q {
						dot += v * keys[j*stride+lo+i]
					}
					if !almostEqual(s, dot, 1e-5, 1e-5) {
						t.Fatalf("%d: score[%d] got %v want %v", n, i, s, dot)
					}
					for j := range want {
						want[j] += dot * values[(lo+i)*64+j]
					}
				}
				for j := range want {
					if !almostEqual(got[j], want[j], 1e-4, 1e-4) {
						t.Fatalf("%d: pool[%d] got %v want %v", n, j, got[j], want[j])
					}
				}
			}
		})
	}
}

func TestAttendQKVHead(t *testing.T) {
	orig := matrix.ActiveTier()
	defer matrix.SetTier(orig)

	const hidden = 128 // 2 heads of 64
	const headOffset = 64
	const factor = float32(1 / (2 * math.Sqrt2))
	rot := make([]float32, 256*64)
	for i := range 32 {
		freq := 1 / float32(math.Pow(160000, float64(i)/32))
		for pos := range 256 {
			s, c := math.Sincos(float64(float32(pos) * freq))
			rot[pos*64+i] = float32(c) * factor
			rot[pos*64+i+32] = float32(s) * factor
		}
	}

	for _, tier := range matrix.SupportedTiers() {
		t.Run(tier.String(), func(t *testing.T) {
			matrix.SetTier(tier)
			var scratch []float32
			for _, n := range []int{1, 2, 5, 6, 7, 13, 64, 65, 128, 129, 195} {
				qkv := make([]float32, n*3*hidden)
				for i := range qkv {
					qkv[i] = float32((i*31+i/17*19)%113-56) / 37
				}
				for _, radius := range []int{0, 64} {
					dst := make([]float32, n*hidden)
					scratch = matrix.AttendQKVHead(dst, qkv, rot, scratch, nil, n, hidden, headOffset, radius)

					// Verify split AttendQKVHeadRange with non-zero qStart matches AttendQKVHead.
					if n > 1 {
						split := n / 3
						if split == 0 {
							split = 1
						}
						packed := make([]float32, matrix.HeadKVSize(n))
						matrix.PackQKVHead(packed, qkv, rot, n, hidden, headOffset)
						dstSplit := make([]float32, n*hidden)
						var work matrix.AttendWork
						matrix.AttendQKVHeadRange(dstSplit, qkv, rot, packed, &work, n, hidden, headOffset, radius, 0, split)
						matrix.AttendQKVHeadRange(dstSplit, qkv, rot, packed, &work, n, hidden, headOffset, radius, split, n)
						work.ClearActive()
						for idx := range dst {
							if !almostEqual(dstSplit[idx], dst[idx], 1e-6, 1e-6) {
								t.Fatalf("tier=%s n=%d radius=%d split=%d idx=%d got %v want %v", tier, n, radius, split, idx, dstSplit[idx], dst[idx])
							}
						}
					}

					// Naive reference
					rotVec := func(src, r []float32) [64]float32 {
						var out [64]float32
						for j := range 32 {
							a, b := src[j], src[j+32]
							out[j] = a*r[j] - b*r[j+32]
							out[j+32] = b*r[j] + a*r[j+32]
						}
						return out
					}
					ks := make([][64]float32, n)
					for i := range n {
						ks[i] = rotVec(qkv[i*3*hidden+hidden+headOffset:], rot[i*64:])
					}
					for i := range n {
						qv := rotVec(qkv[i*3*hidden+headOffset:], rot[i*64:])
						lo, hi := 0, n
						if radius > 0 {
							lo, hi = max(0, i-radius), min(n, i+radius+1)
						}
						sc := make([]float64, hi-lo)
						peak := math.Inf(-1)
						for j := lo; j < hi; j++ {
							var dot float64
							for d := range 64 {
								dot += float64(qv[d]) * float64(ks[j][d])
							}
							sc[j-lo] = dot
							if dot > peak {
								peak = dot
							}
						}
						var sum float64
						for k := range sc {
							sc[k] = math.Exp(sc[k] - peak)
							sum += sc[k]
						}
						const relTol, absTol = float32(1e-4), float32(2e-5)
						for d := range 64 {
							var acc float64
							for j := lo; j < hi; j++ {
								acc += (sc[j-lo] / sum) * float64(qkv[j*3*hidden+2*hidden+headOffset+d])
							}
							gotVal := dst[i*hidden+headOffset+d]
							if !almostEqual(gotVal, float32(acc), relTol, absTol) {
								t.Fatalf("tier=%s n=%d radius=%d pos=%d dim=%d got %v want %v", tier, n, radius, i, d, gotVal, float32(acc))
							}
						}
					}
				}
			}
		})
	}
}

func TestPoolParallel(t *testing.T) {
	for _, w := range []int{1, 2, 4, 8} {
		p := matrix.NewPool(w)
		p.Begin()
		for round := range 20 {
			n := 137 + round
			out := make([]int, n)
			p.Parallel(n, func(worker, task int) {
				if worker < 0 || worker >= w {
					t.Errorf("invalid worker id %d for pool size %d", worker, w)
				}
				out[task] = task*3 + round
			})
			for i, v := range out {
				if v != i*3+round {
					t.Fatalf("workers=%d round=%d task=%d got %d", w, round, i, v)
				}
			}
		}
		p.End()
		p.Close()
	}

	// Regression test for P-oversubscription spin convoys: even when more pool
	// workers exist than GOMAXPROCS Ps, back-to-back barriers must complete
	// cleanly without waiting on parked or preempted workers.
	prev := runtime.GOMAXPROCS(2)
	defer runtime.GOMAXPROCS(prev)
	p := matrix.NewPool(12)
	defer p.Close()
	start := time.Now()
	p.Begin()
	for round := range 120 {
		out := make([]int, 12)
		p.Parallel(len(out), func(_ int, task int) {
			out[task] = task + round + 1
		})
		for i, v := range out {
			if v != i+round+1 {
				t.Fatalf("oversubscribed round=%d task=%d got %d", round, i, v)
			}
		}
	}
	p.End()
	if d := time.Since(start); d > 2*time.Second {
		t.Fatalf("oversubscribed pool stalled for %v across 120 small barriers", d)
	}

	// Regression test for heavy CPU contention: pool workers must park instead
	// of busy-spinning against other runnable goroutines when tasks slow down.
	runtime.GOMAXPROCS(prev)
	delayed := make(chan chan struct{}, 1)
	var stopBurn atomic.Bool
	var burnWG sync.WaitGroup
	nBurn := max(2, runtime.GOMAXPROCS(0))
	burnWG.Add(nBurn)
	defer func() {
		stopBurn.Store(true)
		burnWG.Wait()
	}()
	for range nBurn {
		go func() {
			defer burnWG.Done()
			var acc uint64
			for !stopBurn.Load() {
				var resume chan struct{}
				select {
				case resume = <-delayed:
				default:
				}
				for range 2000 {
					acc = acc*6364136223846793005 + 1
				}
				if resume != nil {
					close(resume)
				}
				runtime.Gosched()
			}
			if acc == 42 {
				t.Log(acc)
			}
		}()
	}
	p2 := matrix.NewPool(12)
	defer p2.Close()
	start2 := time.Now()
	p2.Begin()
	for round := range 100 {
		out := make([]int, 16)
		p2.Parallel(len(out), func(_ int, task int) {
			if task == 15 {
				// Hold the last task until a competing goroutine has done a round of CPU work.
				resume := make(chan struct{})
				delayed <- resume
				<-resume
			}
			out[task] = task + round
		})
		for i, v := range out {
			if v != i+round {
				p2.End()
				t.Fatalf("contended round=%d task=%d got %d", round, i, v)
			}
		}
	}
	p2.End()
	if d := time.Since(start2); d > 2*time.Second {
		t.Fatalf("contended pool stalled for %v across 100 barriers", d)
	}
}

func TestEdgeCasesAndNonFinite(t *testing.T) {
	orig := matrix.ActiveTier()
	defer matrix.SetTier(orig)

	nan := float32(math.NaN())
	posInf := float32(math.Inf(1))

	for _, tier := range matrix.SupportedTiers() {
		t.Run(tier.String(), func(t *testing.T) {
			matrix.SetTier(tier)

			// 1. GeLU must propagate NaN and preserve +Inf.
			gv := make([]float32, 16)
			gv[0], gv[1], gv[2] = nan, posInf, -5.0
			matrix.GeLU(gv)
			if !math.IsNaN(float64(gv[0])) {
				t.Fatalf("gelu(NaN) = %v, want NaN", gv[0])
			}
			if !math.IsInf(float64(gv[1]), 1) {
				t.Fatalf("gelu(+Inf) = %v, want +Inf", gv[1])
			}

			// 2. Softmax must propagate NaN (never silently produce finite probabilities).
			sv := make([]float32, 16)
			sv[3] = nan
			matrix.Softmax(sv)
			if !math.IsNaN(float64(sv[3])) {
				t.Fatalf("softmax(NaN)[3] = %v, want NaN", sv[3])
			}

			// 3. LayerNorm, AddLayerNormWindows, and GeGLUWindows must propagate
			// NaN and ±Inf into outputs and [lo, hi] ranges even when later rows
			// or parallel chunks are finite, and must handle in-place aliasing.
			gain := make([]float32, 64)
			for i := range gain {
				gain[i] = 1
			}
			lnIn := make([]float32, 128)
			lnIn[0] = nan
			lnIn[64] = 1.5 // finite second row must not overwrite sticky NaN range
			lnOut := make([]float32, 128)
			matrix.LayerNorm(nil, lnOut, lnIn, gain, nil)
			if !math.IsNaN(float64(lnOut[0])) {
				t.Fatalf("layernorm(NaN)[0] = %v, want NaN", lnOut[0])
			}
			var lnLo, lnHi [1]float32
			matrix.LayerNormWindows(nil, lnOut, lnIn, gain, []int{0, 2}, lnLo[:], lnHi[:])
			if !math.IsNaN(float64(lnLo[0])) || !math.IsNaN(float64(lnHi[0])) {
				t.Fatalf("LayerNormWindows(early NaN) range = [%v, %v], want [NaN, NaN]", lnLo[0], lnHi[0])
			}
			// +Inf / -Inf must also propagate as NaN through LayerNorm.
			for _, infVal := range []float32{posInf, float32(math.Inf(-1))} {
				infIn := make([]float32, 64)
				infIn[0] = infVal
				matrix.LayerNorm(nil, infIn, infIn, gain, nil) // also tests dst == src aliasing
				if !math.IsNaN(float64(infIn[0])) {
					t.Fatalf("layernorm(%v, alias)[0] = %v, want NaN", infVal, infIn[0])
				}
			}
			alnX := append([]float32(nil), lnIn...)
			alnD := make([]float32, 128)
			matrix.AddLayerNormWindows(nil, alnX, alnD, lnOut, gain, []int{0, 2}, lnLo[:], lnHi[:])
			if !math.IsNaN(float64(lnLo[0])) || !math.IsNaN(float64(lnHi[0])) {
				t.Fatalf("AddLayerNormWindows(early NaN) range = [%v, %v], want [NaN, NaN]", lnLo[0], lnHi[0])
			}
			// In-place aliasing for AddLayerNormWindows (dst == delta) with finite values.
			aliasX := make([]float32, 64)
			aliasD := make([]float32, 64)
			for i := range 64 {
				aliasX[i] = float32(i-32) * 0.25
				aliasD[i] = float32(31-i) * 0.1
			}
			refX := append([]float32(nil), aliasX...)
			refOut := make([]float32, 64)
			matrix.AddLayerNormWindows(nil, refX, aliasD, refOut, gain, []int{0, 1}, lnLo[:], lnHi[:])
			matrix.AddLayerNormWindows(nil, aliasX, aliasD, aliasD, gain, []int{0, 1}, lnLo[:], lnHi[:])
			for i := range 64 {
				if !almostEqual(aliasD[i], refOut[i], 1e-6, 1e-6) {
					t.Fatalf("AddLayerNormWindows(dst==delta)[%d] = %v, want %v", i, aliasD[i], refOut[i])
				}
			}
			// GeGLUWindows with early NaN followed by finite row must keep sticky NaN bounds.
			gegluSrc := make([]float32, 2*128)
			gegluSrc[0] = nan
			for i := 128; i < len(gegluSrc); i++ {
				gegluSrc[i] = 1.0
			}
			gegluDst := make([]float32, 2*64)
			matrix.GeGLUWindows(nil, gegluDst, gegluSrc, 64, []int{0, 2}, lnLo[:], lnHi[:])
			if !math.IsNaN(float64(lnLo[0])) || !math.IsNaN(float64(lnHi[0])) {
				t.Fatalf("GeGLUWindows(early NaN) range = [%v, %v], want [NaN, NaN]", lnLo[0], lnHi[0])
			}
			// Multi-chunk parallel early-NaN propagation (> 48 rows triggers parallel chunks).
			parPool := matrix.NewPool(4)
			parPool.Begin()
			parRows := 64
			parIn := make([]float32, parRows*64)
			parIn[0] = nan
			for i := 64; i < len(parIn); i++ {
				parIn[i] = 0.5
			}
			parOut := make([]float32, parRows*64)
			matrix.LayerNormWindows(parPool, parOut, parIn, gain, []int{0, parRows}, lnLo[:], lnHi[:])
			if !math.IsNaN(float64(lnLo[0])) || !math.IsNaN(float64(lnHi[0])) {
				parPool.End()
				parPool.Close()
				t.Fatalf("parallel LayerNormWindows(early NaN) range = [%v, %v], want [NaN, NaN]", lnLo[0], lnHi[0])
			}
			parPool.End()
			parPool.Close()

			// 3b. AttendQKVHead must propagate NaN from Q, single K, and V (even
			// when V's softmax weight underflows to 0.0) across single- and
			// multi-block sequences and both global and local windows.
			for _, n := range []int{16, 130} {
				const hdim = 768
				rot := make([]float32, n*64)
				for i := range rot {
					rot[i] = 0.25
				}
				for _, radius := range []int{0, 64} {
					for _, kind := range []string{"q", "k", "v_underflow"} {
						qkv := make([]float32, n*3*hdim)
						for i := range qkv {
							qkv[i] = 0.1
						}
						switch kind {
						case "q":
							qkv[0] = nan
						case "k":
							qkv[hdim] = nan
						case "v_underflow":
							// Give key 1 a huge score so key 0's softmax weight flushes to 0.0,
							// while key 0 is in-window for query 0 and has NaN in V[0].
							for d := range 64 {
								qkv[d] = 10
								qkv[1*3*hdim+hdim+d] = 10
							}
							qkv[2*hdim] = nan
						}
						out := make([]float32, n*hdim)
						matrix.AttendQKVHead(out, qkv, rot, nil, nil, n, hdim, 0, radius)
						if !math.IsNaN(float64(out[0])) {
							t.Fatalf("attend(NaN) n=%d radius=%d kind=%s out[0] = %v, want NaN", n, radius, kind, out[0])
						}
					}
				}
			}

			// 3c. Quantized Mul must propagate early-index NaN through range scans
			// and handle tiny positive subnormal scales without +Inf overflow.
			{
				w := make([]int8, 128*64)
				for i := range w {
					w[i] = 1
				}
				scales := make([]float32, 64)
				for i := range scales {
					scales[i] = 1
				}
				m := matrix.Int8(128, 64, w, scales)
				var ws matrix.Workspace
				xNaN := make([]float32, 128)
				xNaN[0] = nan // early index followed by finite elements
				dstNaN := make([]float32, 64)
				if err := ws.Mul(t.Context(), m, dstNaN, xNaN); err != nil {
					t.Fatal(err)
				}
				if !math.IsNaN(float64(dstNaN[0])) {
					t.Fatalf("mul(early NaN)[0] = %v, want NaN", dstNaN[0])
				}

				xTiny := make([]float32, 128)
				for i := range xTiny {
					xTiny[i] = 1e-37
				}
				xTiny[0] = -1e-37
				dstTiny := make([]float32, 64)
				if err := ws.Mul(t.Context(), m, dstTiny, xTiny); err != nil {
					t.Fatal(err)
				}
				// Sum of 127*(+1e-37) + 1*(-1e-37) = 126e-37; must be finite and positive.
				if math.IsNaN(float64(dstTiny[0])) || math.IsInf(float64(dstTiny[0]), 0) || dstTiny[0] <= 0 {
					t.Fatalf("mul(tiny scale)[0] = %v, want finite positive (~1.26e-35)", dstTiny[0])
				}
			}

			// 4. AddLayerNormWindows and GeGLUWindows with > 32 workers and > 64 windows.
			p := matrix.NewPool(48)
			defer p.Close()
			const nWin = 70
			offs := make([]int, nWin+1)
			for i := range nWin {
				offs[i+1] = offs[i] + 2
			}
			total := offs[nWin]
			x := make([]float32, total*64)
			delta := make([]float32, total*64)
			dst := make([]float32, total*64)
			lo, hi := make([]float32, nWin), make([]float32, nWin)
			matrix.AddLayerNormWindows(p, x, delta, dst, gain, offs, lo, hi)
			matrix.LayerNormWindows(p, dst, x, gain, offs, lo, hi)
			srcG := make([]float32, total*128)
			dstG := make([]float32, total*64)
			matrix.GeGLUWindows(p, dstG, srcG, 64, offs, lo, hi)
		})
	}
}

func BenchmarkProjection(b *testing.B) {
	const n = 768
	for _, rows := range []int{16, 128} {
		for _, quantized := range []bool{true, false} {
			b.Run(fmt.Sprintf("rows=%d/int8=%t", rows, quantized), func(b *testing.B) {
				k := 1152
				if quantized {
					k = 768
				}
				x := make([]float32, k*rows)
				for i := range x {
					x[i] = float32((i*73)%193-128) / 16
				}
				dst := make([]float32, n*rows)
				var m *matrix.Matrix
				if quantized {
					w := make([]int8, k*n)
					for i := range w {
						w[i] = int8(i*17%127 - 63)
					}
					scales := make([]float32, n)
					for i := range scales {
						scales[i] = .01
					}
					m = matrix.Int8(k, n, w, scales)
				} else {
					w := make([]float32, k*n)
					for i := range w {
						w[i] = float32(i*17%127-63) / 128
					}
					m = matrix.Float(k, n, w)
				}
				var workspace matrix.Workspace
				if err := workspace.Mul(b.Context(), m, dst, x); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				for b.Loop() {
					if err := workspace.Mul(b.Context(), m, dst, x); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func BenchmarkAttention(b *testing.B) {
	for _, n := range []int{20, 129, 256} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			var q, dst [64]float32
			for i := range q {
				q[i] = float32(i-32) / 17
			}
			keys := make([]float32, n*64)
			for i := range keys {
				keys[i] = float32(i*47%193-96) / 29
			}
			scores := make([]float32, n)
			b.ReportAllocs()
			for b.Loop() {
				matrix.Scores64(scores, q[:], keys, n)
				matrix.Pool64(dst[:], scores, keys)
			}
		})
	}
}
