// Package encoder executes Lacuna's quantized mmBERT and its three prediction
// heads on one or more packed unpadded sequences at a time.
package encoder

import (
	"context"
	"errors"

	"github.com/nmeilick/go-lacuna/internal/matrix"
)

const (
	maxTokens     = 2048
	vocab         = 256000
	hidden        = 768
	intermediate  = 1152
	headSize      = 64
	bytesPerToken = 16
)

// Model holds immutable parameters. Runs may proceed concurrently.
type Model struct {
	embedding      []byte
	embLUT         [256]float32
	initial, final norm
	layers         [22]layer
	rotation       [maxTokens * headSize]float32
	heads          heads
}

type layer struct {
	attnNorm, mlpNorm   norm
	qkv, attn, up, down *matrix.Matrix
}

type norm struct {
	gain, bias []float32
}

// WindowInput contains the validated token and byte-feature arrays for one window.
type WindowInput struct {
	IDs   []int
	Chars []int
}

// Scratch holds reusable activation and workspace buffers for a worker slot so
// steady-state inference avoids megabyte-scale per-window allocations. Call
// Clear when retiring or releasing a scratch slot.
type Scratch struct {
	ws              matrix.Workspace
	x               []float32
	normed          []float32
	proj            []float32
	gated           []float32
	charsFlat       []int
	offsets         []int
	winLo           []float32
	winHi           []float32
	attnScratch     [][]float32
	attnScratchPeak []int
	attnWork        []matrix.AttendWork
	convBuf         [][bytesPerToken * charDim]float32
	attnKV          []float32
	charPooled      []float32
	poolScores      []float32
	summaries       []float32
	rubWork         []float32
	rubFlat         []float32
	byteFeats       []float32
	byteFeatsPeak   int
	charCtx         []float32
	charCtxPeak     int
	boundWork       []float32
	boundWorkPeak   int
}

// Clear zeroes the full capacity of all retained buffers so no sensitive
// inputs or activation intermediates linger after Engine.Close or Model.Run.
func (s *Scratch) Clear() {
	if s == nil {
		return
	}
	s.ws.Clear()
	clear(s.x[:cap(s.x)])
	clear(s.normed[:cap(s.normed)])
	clear(s.proj[:cap(s.proj)])
	clear(s.gated[:cap(s.gated)])
	clear(s.charsFlat[:cap(s.charsFlat)])
	clear(s.offsets[:cap(s.offsets)])
	clear(s.winLo[:cap(s.winLo)])
	clear(s.winHi[:cap(s.winHi)])
	for i := range s.attnScratch {
		clear(s.attnScratch[i][:cap(s.attnScratch[i])])
	}
	for i := range s.attnWork {
		s.attnWork[i].Clear()
	}
	clear(s.convBuf[:cap(s.convBuf)])
	clear(s.attnKV[:cap(s.attnKV)])
	clear(s.charPooled[:cap(s.charPooled)])
	clear(s.poolScores[:cap(s.poolScores)])
	clear(s.summaries[:cap(s.summaries)])
	clear(s.rubWork[:cap(s.rubWork)])
	clear(s.rubFlat[:cap(s.rubFlat)])
	clear(s.byteFeats[:cap(s.byteFeats)])
	clear(s.charCtx[:cap(s.charCtx)])
	clear(s.boundWork[:cap(s.boundWork)])
	clear(s.attnScratchPeak)
	s.byteFeatsPeak, s.charCtxPeak, s.boundWorkPeak = 0, 0, 0
}

// clearActive zeroes up to the peak lengths touched by the just-completed batch
// and resets lengths and peaks to 0 so zero residue survives even when slices
// shrink mid-batch, without re-zeroing unused tail capacity on small calls.
func (s *Scratch) clearActive() {
	if s == nil {
		return
	}
	s.ws.ClearActive()
	clear(s.x)
	s.x = s.x[:0]
	clear(s.normed)
	s.normed = s.normed[:0]
	clear(s.proj)
	s.proj = s.proj[:0]
	clear(s.gated)
	s.gated = s.gated[:0]
	clear(s.charsFlat)
	s.charsFlat = s.charsFlat[:0]
	clear(s.winLo)
	s.winLo = s.winLo[:0]
	clear(s.winHi)
	s.winHi = s.winHi[:0]
	for i := range s.attnScratch {
		if n := min(max(len(s.attnScratch[i]), s.attnScratchPeak[i]), cap(s.attnScratch[i])); n > 0 {
			clear(s.attnScratch[i][:n])
		}
		s.attnScratch[i] = s.attnScratch[i][:0]
		s.attnScratchPeak[i] = 0
	}
	for i := range s.attnWork {
		s.attnWork[i].ClearActive()
	}
	clear(s.convBuf)
	clear(s.attnKV)
	s.attnKV = s.attnKV[:0]
	clear(s.charPooled)
	s.charPooled = s.charPooled[:0]
	clear(s.poolScores)
	s.poolScores = s.poolScores[:0]
	clear(s.summaries)
	s.summaries = s.summaries[:0]
	clear(s.rubWork)
	s.rubWork = s.rubWork[:0]
	clear(s.rubFlat)
	s.rubFlat = s.rubFlat[:0]
	if n := min(max(len(s.byteFeats), s.byteFeatsPeak), cap(s.byteFeats)); n > 0 {
		clear(s.byteFeats[:n])
	}
	s.byteFeats = s.byteFeats[:0]
	s.byteFeatsPeak = 0
	if n := min(max(len(s.charCtx), s.charCtxPeak), cap(s.charCtx)); n > 0 {
		clear(s.charCtx[:n])
	}
	s.charCtx = s.charCtx[:0]
	s.charCtxPeak = 0
	if n := min(max(len(s.boundWork), s.boundWorkPeak), cap(s.boundWork)); n > 0 {
		clear(s.boundWork[:n])
	}
	s.boundWork = s.boundWork[:0]
	s.boundWorkPeak = 0
}

func (s *Scratch) ensureAttnWorkers(workers int) {
	if workers < 1 {
		workers = 1
	}
	if len(s.attnScratch) < workers {
		next := make([][]float32, workers)
		copy(next, s.attnScratch)
		s.attnScratch = next
		peaks := make([]int, workers)
		copy(peaks, s.attnScratchPeak)
		s.attnScratchPeak = peaks
	}
	if len(s.attnWork) < workers {
		next := make([]matrix.AttendWork, workers)
		copy(next, s.attnWork)
		s.attnWork = next
	}
	if len(s.convBuf) < workers {
		s.convBuf = make([][bytesPerToken * charDim]float32, workers)
	}
}

func resizeSlice[T any](buf []T, n int) []T {
	if n > cap(buf) {
		if cap(buf) > 0 {
			clear(buf[:cap(buf)])
		}
		return make([]T, n)
	}
	return buf[:n]
}

var errInputs = errors.New("lacuna: invalid encoder input")
var errOutput = errors.New("lacuna: non-finite prediction")

// Run predicts flattened emissions, rubric logits and byte logits for one
// sequence (eager mode, preserved for direct encoder callers and tests).
func (m *Model) Run(ctx context.Context, ids, chars []int) ([]float32, []float32, []float32, error) {
	var sc Scratch
	defer sc.Clear()
	var emOut, rubOut, edgOut []float32
	err := m.RunBatch(ctx, nil, &sc, []WindowInput{{IDs: ids, Chars: chars}},
		func([4]float32) bool { return true },
		func(_ int, rubric [4]float32, emissions []float32, boundary func() ([]float32, error)) error {
			if !allFinite(rubric[:]) || !allFinite(emissions) {
				return errOutput
			}
			rubOut = append([]float32(nil), rubric[:]...)
			emOut = emissions
			var berr error
			edgOut, berr = boundary()
			return berr
		})
	if err != nil {
		return nil, nil, nil, err
	}
	return emOut, rubOut, edgOut, nil
}

// RunBatch executes one or more unpadded windows packed contiguously through
// the 22-layer encoder using pool for intra-op parallelism and sc for reusable
// scratch. Dense projections stream the 125 MB weights once across all packed
// windows while quantizing each window independently for bit-identical outputs.
//
// After the rubric head runs, needSpan(rubric) decides whether each window
// needs span-head evaluation. decode receives the window index, its 4 rubric
// logits, its span emissions (nil when needSpan returned false), and a lazy
// boundary() callback that computes byte-boundary logits only if decode finds
// at least one candidate secret span.
func (m *Model) RunBatch(
	ctx context.Context,
	pool *matrix.Pool,
	sc *Scratch,
	windows []WindowInput,
	needSpan func(rubric [4]float32) bool,
	decode func(win int, rubric [4]float32, emissions []float32, boundary func() ([]float32, error)) error,
) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(windows) == 0 {
		return nil
	}
	if sc == nil {
		sc = &Scratch{}
	}
	defer sc.clearActive()

	numWin := len(windows)
	offsets := resizeSlice(sc.offsets, numWin+1)
	sc.offsets = offsets
	offsets[0] = 0
	for w, win := range windows {
		n := len(win.IDs)
		if n < 2 || n > maxTokens || len(win.Chars) != n*bytesPerToken {
			return errInputs
		}
		for _, id := range win.IDs {
			if uint(id) >= vocab {
				return errInputs
			}
		}
		for _, ch := range win.Chars {
			if uint(ch) > 256 {
				return errInputs
			}
		}
		offsets[w+1] = offsets[w] + n
	}

	total := offsets[numWin]
	size := total * hidden
	x := resizeSlice(sc.x, size)
	normed := resizeSlice(sc.normed, size)
	proj := resizeSlice(sc.proj, 3*size)
	gated := resizeSlice(sc.gated, total*intermediate)
	charsFlat := resizeSlice(sc.charsFlat, total*bytesPerToken)
	winLo := resizeSlice(sc.winLo, numWin)
	winHi := resizeSlice(sc.winHi, numWin)
	sc.x, sc.normed, sc.proj, sc.gated = x, normed, proj, gated
	sc.charsFlat, sc.winLo, sc.winHi = charsFlat, winLo, winHi

	if pool != nil {
		pool.Begin()
		defer pool.End()
	}

	// Gather embeddings and flatten character byte IDs across all packed windows.
	lut := &m.embLUT
	embedWin := func(w int) {
		r0 := offsets[w]
		win := windows[w]
		copy(charsFlat[r0*bytesPerToken:(r0+len(win.IDs))*bytesPerToken], win.Chars)
		for i, id := range win.IDs {
			row := x[(r0+i)*hidden : (r0+i+1)*hidden]
			embRow := m.embedding[id*hidden : (id+1)*hidden]
			for j, b := range embRow {
				row[j] = lut[b]
			}
		}
	}
	if pool != nil && pool.Workers() > 1 && numWin > 1 {
		pool.Parallel(numWin, func(_, w int) { embedWin(w) })
	} else {
		for w := range numWin {
			embedWin(w)
		}
	}

	// Initial LayerNorm simultaneously computes [winLo, winHi] for Layer 0 QKV.
	matrix.LayerNormWindows(pool, x, x, m.initial.gain, offsets, winLo, winHi)

	for i := range m.layers {
		if err := ctx.Err(); err != nil {
			return err
		}
		p := &m.layers[i]
		src := x
		if i > 0 {
			src = normed
		}
		if err := sc.ws.MulPackedRange(ctx, pool, p.qkv, proj, src, offsets, winLo, winHi); err != nil {
			return err
		}
		if err := m.attendPacked(ctx, pool, sc, normed, proj, offsets, i%3 == 0); err != nil {
			return err
		}
		if err := sc.ws.MulPacked(ctx, pool, p.attn, proj[:size], normed, offsets); err != nil {
			return err
		}
		// Fuse residual add (x += attn_out) with mlpNorm and [winLo, winHi] tracking.
		matrix.AddLayerNormWindows(pool, x, proj[:size], normed, p.mlpNorm.gain, offsets, winLo, winHi)

		if err := sc.ws.MulPackedRange(ctx, pool, p.up, proj, normed, offsets, winLo, winHi); err != nil {
			return err
		}
		// Fuse GeGLU with [winLo, winHi] tracking so quantized down projections skip range scan.
		matrix.GeGLUWindows(pool, gated, proj, intermediate, offsets, winLo, winHi)
		if err := sc.ws.MulPackedRange(ctx, pool, p.down, normed, gated, offsets, winLo, winHi); err != nil {
			return err
		}
		if i+1 < len(m.layers) {
			// Fuse residual add (x += mlp_out) with next layer's attnNorm.
			matrix.AddLayerNormWindows(pool, x, normed, normed, m.layers[i+1].attnNorm.gain, offsets, winLo, winHi)
		} else {
			// Fuse final residual add (x += mlp_out) with final LayerNorm.
			matrix.AddLayerNormWindows(pool, x, normed, x, m.final.gain, offsets, winLo, winHi)
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}

	if err := m.heads.fuseCharFeatures(ctx, pool, &sc.ws, sc, x, charsFlat, offsets); err != nil {
		return err
	}

	rubrics, err := m.heads.runRubrics(ctx, pool, &sc.ws, sc, x, offsets)
	if err != nil {
		return err
	}

	// Evaluate span and boundary heads lazily only on windows that pass the rubric gate.
	for w := range numWin {
		if err := ctx.Err(); err != nil {
			return err
		}
		rub := rubrics[w]
		if !allFinite(rub[:]) || !needSpan(rub) {
			if err := decode(w, rub, nil, nil); err != nil {
				return err
			}
			continue
		}
		r0, r1 := offsets[w], offsets[w+1]
		xWin := x[r0*hidden : r1*hidden]
		em, err := m.heads.runSpanWindow(ctx, pool, &sc.ws, sc, xWin)
		if err != nil {
			return err
		}
		charsWin := charsFlat[r0*bytesPerToken : r1*bytesPerToken]
		var edges []float32
		var edgeErr error
		computed := false
		boundary := func() ([]float32, error) {
			if !computed {
				computed = true
				edges, edgeErr = m.heads.runBoundaryWindow(ctx, pool, &sc.ws, sc, xWin, charsWin)
			}
			return edges, edgeErr
		}
		if err := decode(w, rub, em, boundary); err != nil {
			return err
		}
	}
	return ctx.Err()
}
