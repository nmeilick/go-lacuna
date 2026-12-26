package encoder

import (
	"context"
	"math"

	"github.com/nmeilick/go-lacuna/internal/matrix"
)

const (
	charDim    = 32
	featureDim = 2 * charDim
)

type heads struct {
	conv3, conv5                               convolution
	gate, temperature                          float32
	charProjection, attentionPool, charContext projection
	charNorm                                   norm
	span, rubric, boundary                     classifier
}

// convolution precomputes emb[256, 32] × weight[size, 32, 32] once at Open time
// into table[size][256][32] so runtime convolution replaces 1,024 FLOPs per tap
// with one 32-float vector addition.
type convolution struct {
	table    []float32 // [size * 256 * charDim]
	bias     [charDim]float32
	geluBias [charDim]float32
	size     int
}

type projection struct {
	weights *matrix.Matrix
	bias    []float32
}

type classifier struct {
	in, out projection
	norm    norm
}

func (t *tensors) loadHeads() heads {
	project := func(name, weight string, in, out int) projection {
		if weight == "" {
			weight = name + ".weight_Transposed"
		}
		return projection{t.linear(weight, in, out), t.floats(name+".bias", out)}
	}
	normalize := func(name string, width int) norm {
		return norm{t.floats(name+".weight", width), t.floats(name+".bias", width)}
	}
	charEmb := t.floats("core.char_cnn.char_emb.weight", 257*charDim)
	return heads{
		conv3:          t.conv("core.char_cnn.conv3", 3, charEmb),
		conv5:          t.conv("core.char_cnn.conv5", 5, charEmb),
		gate:           t.floats("core.char_cnn.gate", 1)[0],
		temperature:    t.floats("core.rubric_temperature", 1)[0],
		charProjection: project("core.char_cnn.proj", "", featureDim, hidden),
		attentionPool:  project("core.attn_pool", matmul(4972), hidden, 1),
		charContext:    project("core.char_ctx_proj", matmul(4973), hidden, featureDim),
		charNorm:       normalize("core.char_cnn.norm", hidden),
		span: classifier{
			project("core.span_head.0", matmul(4970), hidden, hidden),
			project("core.span_head.4", matmul(4971), hidden, 21),
			normalize("core.span_head.2", hidden),
		},
		rubric: classifier{
			project("core.rubric_head.0", "", 2*hidden, hidden),
			project("core.rubric_head.4", "", hidden, 4),
			normalize("core.rubric_head.2", hidden),
		},
		boundary: classifier{
			project("core.char_boundary_head.0", matmul(4974), featureDim, featureDim),
			project("core.char_boundary_head.3", matmul(4975), featureDim, 1),
			normalize("core.char_boundary_head.2", featureDim),
		},
	}
}

func (t *tensors) conv(name string, size int, charEmb []float32) convolution {
	// Export layout is [out, in, kernel]. Precompute table[k][byte][out] = sum_in emb[byte, in] * w[out, in, k].
	data := t.floats(name+".weight", charDim*charDim*size)
	biasSlice := t.floats(name+".bias", charDim)
	table := make([]float32, size*256*charDim)
	for k := range size {
		for b := range 256 {
			embRow := charEmb[b*charDim : (b+1)*charDim]
			dst := table[(k*256+b)*charDim : (k*256+b+1)*charDim]
			for out := range charDim {
				var sum float32
				wBase := out*charDim*size + k
				for in := range charDim {
					sum += embRow[in] * data[wBase+in*size]
				}
				dst[out] = sum
			}
		}
	}
	var c convolution
	c.table = table
	c.size = size
	copy(c.bias[:], biasSlice)
	copy(c.geluBias[:], biasSlice)
	matrix.GeLU(c.geluBias[:])
	return c
}

// applyPooled computes only the max-pooled [charDim] feature vector for one
// non-padding token. Positions strictly beyond tokLen + size/2 - 1 have no
// active kernel taps and share the precomputed geluBias constant.
func (c *convolution) applyPooled(pooled []float32, buf *[bytesPerToken * charDim]float32, ids []int, tokLen int) {
	half := c.size / 2
	activePos := min(bytesPerToken, tokLen+half)
	for pos := range activePos {
		y := buf[pos*charDim : (pos+1)*charDim]
		copy(y, c.bias[:])
		for k := range c.size {
			index := pos + k - half
			if index < 0 || index >= tokLen {
				continue
			}
			b := ids[index]
			if b >= 256 {
				continue
			}
			matrix.Add(nil, y, c.table[(k*256+b)*charDim:(k*256+b+1)*charDim])
		}
	}
	matrix.GeLU(buf[:activePos*charDim])
	copy(pooled[:charDim], buf[:charDim])
	for pos := 1; pos < activePos; pos++ {
		y := buf[pos*charDim : (pos+1)*charDim]
		for i := range charDim {
			if y[i] > pooled[i] {
				pooled[i] = y[i]
			}
		}
	}
	if activePos < bytesPerToken {
		for i := range charDim {
			if c.geluBias[i] > pooled[i] {
				pooled[i] = c.geluBias[i]
			}
		}
	}
}

// applyBytes computes the full [bytesPerToken, featureDim] unpooled slice
// (at offset 0 for conv3 or charDim for conv5) for a single token when the
// boundary head is needed on a detected secret span.
func (c *convolution) applyBytes(features []float32, buf *[bytesPerToken * charDim]float32, ids []int) {
	tokLen := 0
	for tokLen < bytesPerToken && ids[tokLen] < 256 {
		tokLen++
	}
	half := c.size / 2
	activePos := min(bytesPerToken, tokLen+half)
	for pos := range activePos {
		y := buf[pos*charDim : (pos+1)*charDim]
		copy(y, c.bias[:])
		for k := range c.size {
			index := pos + k - half
			if index < 0 || index >= tokLen {
				continue
			}
			b := ids[index]
			if b >= 256 {
				continue
			}
			matrix.Add(nil, y, c.table[(k*256+b)*charDim:(k*256+b+1)*charDim])
		}
	}
	if activePos > 0 {
		matrix.GeLU(buf[:activePos*charDim])
	}
	for pos := range activePos {
		copy(features[pos*featureDim:pos*featureDim+charDim], buf[pos*charDim:(pos+1)*charDim])
	}
	for pos := activePos; pos < bytesPerToken; pos++ {
		copy(features[pos*featureDim:pos*featureDim+charDim], c.geluBias[:])
	}
}

func (p projection) apply(ctx context.Context, pool *matrix.Pool, ws *matrix.Workspace, dst, x []float32, offsets []int) error {
	if err := ws.MulPacked(ctx, pool, p.weights, dst, x, offsets); err != nil {
		return err
	}
	outWidth := len(p.bias)
	rows := len(dst) / outWidth
	if outWidth == 1 {
		b0 := p.bias[0]
		for i := range dst {
			dst[i] += b0
		}
		return nil
	}
	if pool != nil && pool.Workers() > 1 && rows >= 32 {
		chunk := max(8, (rows+pool.Workers()-1)/pool.Workers())
		nChunks := (rows + chunk - 1) / chunk
		pool.Parallel(nChunks, func(_, c int) {
			r0 := c * chunk
			r1 := min(r0+chunk, rows)
			for r := r0; r < r1; r++ {
				matrix.Add(nil, dst[r*outWidth:(r+1)*outWidth], p.bias)
			}
		})
		return nil
	}
	for r := range rows {
		matrix.Add(nil, dst[r*outWidth:(r+1)*outWidth], p.bias)
	}
	return nil
}

func (c classifier) apply(ctx context.Context, pool *matrix.Pool, ws *matrix.Workspace, dst, x, tmp []float32, offsets []int) error {
	if err := c.in.apply(ctx, pool, ws, tmp, x, offsets); err != nil {
		return err
	}
	if pool != nil && pool.Workers() > 1 && len(tmp) >= 32768 {
		chunk := ((len(tmp)/pool.Workers() + 63) &^ 63)
		if chunk < 4096 {
			chunk = 4096
		}
		nChunks := (len(tmp) + chunk - 1) / chunk
		pool.Parallel(nChunks, func(_, ch int) {
			s0 := ch * chunk
			s1 := min(s0+chunk, len(tmp))
			matrix.GeLU(tmp[s0:s1])
		})
	} else {
		matrix.GeLU(tmp)
	}
	matrix.LayerNorm(pool, tmp, tmp, c.norm.gain, c.norm.bias)
	return c.out.apply(ctx, pool, ws, dst, tmp, offsets)
}

// fuseCharFeatures runs the trimmed precomputed CharCNN on all non-pad tokens,
// projects into hidden dimension, normalizes, and adds h.gate * fusion into x.
func (h *heads) fuseCharFeatures(ctx context.Context, pool *matrix.Pool, ws *matrix.Workspace, sc *Scratch, x []float32, chars []int, offsets []int) error {
	total := len(x) / hidden
	pooled := resizeSlice(sc.charPooled, total*featureDim)
	sc.charPooled = pooled
	clear(pooled)
	sc.ensureAttnWorkers(pool.Workers())

	runToken := func(worker, i int) {
		ids := chars[i*bytesPerToken : (i+1)*bytesPerToken]
		if ids[0] >= 256 {
			return
		}
		tokLen := 1
		for tokLen < bytesPerToken && ids[tokLen] < 256 {
			tokLen++
		}
		p := pooled[i*featureDim : (i+1)*featureDim]
		buf := &sc.convBuf[worker]
		h.conv3.applyPooled(p[:charDim], buf, ids, tokLen)
		h.conv5.applyPooled(p[charDim:], buf, ids, tokLen)
	}

	if pool != nil && pool.Workers() > 1 && total >= 48 {
		chunk := max(8, (total+pool.Workers()*2-1)/(pool.Workers()*2))
		nChunks := (total + chunk - 1) / chunk
		pool.Parallel(nChunks, func(worker, c int) {
			t0 := c * chunk
			t1 := min(t0+chunk, total)
			for i := t0; i < t1; i++ {
				runToken(worker, i)
			}
		})
	} else {
		for i := range total {
			runToken(0, i)
		}
	}

	fusion := sc.normed[:len(x)]
	if err := h.charProjection.apply(ctx, pool, ws, fusion, pooled, offsets); err != nil {
		return err
	}
	matrix.LayerNorm(pool, fusion, fusion, h.charNorm.gain, h.charNorm.bias)

	fuseRow := func(i int) {
		if chars[i*bytesPerToken] != 256 {
			matrix.AddScaled(x[i*hidden:(i+1)*hidden], fusion[i*hidden:(i+1)*hidden], h.gate)
		}
	}
	if pool != nil && pool.Workers() > 1 && total >= 32 {
		chunk := max(8, (total+pool.Workers()*2-1)/(pool.Workers()*2))
		nChunks := (total + chunk - 1) / chunk
		pool.Parallel(nChunks, func(_, c int) {
			t0 := c * chunk
			t1 := min(t0+chunk, total)
			for i := t0; i < t1; i++ {
				fuseRow(i)
			}
		})
	} else {
		for i := range total {
			fuseRow(i)
		}
	}
	return nil
}

// runRubrics computes the 4-float rubric logits for every packed window.
// Callers check the rubric gate before running span or boundary heads.
func (h *heads) runRubrics(ctx context.Context, pool *matrix.Pool, ws *matrix.Workspace, sc *Scratch, x []float32, offsets []int) ([][4]float32, error) {
	numWin := len(offsets) - 1
	total := offsets[numWin]
	scores := resizeSlice(sc.poolScores, total)
	sc.poolScores = scores
	if err := h.attentionPool.apply(ctx, pool, ws, scores, x, offsets); err != nil {
		return nil, err
	}
	summaries := resizeSlice(sc.summaries, numWin*2*hidden)
	sc.summaries = summaries
	clear(summaries)

	summarizeWin := func(w int) {
		r0, r1 := offsets[w], offsets[w+1]
		ws := scores[r0:r1]
		matrix.Softmax(ws)
		sum := summaries[w*2*hidden : (w+1)*2*hidden]
		copy(sum[hidden:], x[r0*hidden:(r0+1)*hidden])
		for i, p := range ws {
			row := x[(r0+i)*hidden : (r0+i+1)*hidden]
			matrix.AddScaled(sum[:hidden], row, p)
			maxRow := sum[hidden:]
			for j, v := range row {
				if v > maxRow[j] {
					maxRow[j] = v
				}
			}
		}
	}
	if pool != nil && pool.Workers() > 1 && numWin > 1 {
		pool.Parallel(numWin, func(_, w int) { summarizeWin(w) })
	} else {
		for w := range numWin {
			summarizeWin(w)
		}
	}

	rubWork := resizeSlice(sc.rubWork, numWin*hidden)
	sc.rubWork = rubWork
	rubFlat := resizeSlice(sc.rubFlat, numWin*4)
	sc.rubFlat = rubFlat
	rubOff := make([]int, numWin+1)
	for w := range numWin + 1 {
		rubOff[w] = w
	}
	if err := h.rubric.apply(ctx, pool, ws, rubFlat, summaries, rubWork, rubOff); err != nil {
		return nil, err
	}
	out := make([][4]float32, numWin)
	invTemp := 1 / h.temperature
	for w := range numWin {
		for k := range 4 {
			out[w][k] = rubFlat[w*4+k] * invTemp
		}
	}
	return out, nil
}

// runSpanWindow computes the [n, 21] CRF emission logits for a single window
// that passed the rubric gate. Non-finite checks are deferred to decode so a
// bad window never poisons sibling windows in a dynamically packed batch.
func (h *heads) runSpanWindow(ctx context.Context, pool *matrix.Pool, ws *matrix.Workspace, sc *Scratch, xWin []float32) ([]float32, error) {
	n := len(xWin) / hidden
	emissions := make([]float32, n*21)
	work := sc.normed[:len(xWin)]
	if err := h.span.apply(ctx, pool, ws, emissions, xWin, work, nil); err != nil {
		return nil, err
	}
	return emissions, nil
}

// runBoundaryWindow computes the [n * 16] byte-boundary logits for a single
// window that produced at least one candidate secret span. Running over the
// full active window preserves exact tensor-wide dynamic quantization parity
// with v10 while still skipping 100% of clean and unlocated windows.
func (h *heads) runBoundaryWindow(ctx context.Context, pool *matrix.Pool, ws *matrix.Workspace, sc *Scratch, xWin []float32, charsWin []int) ([]float32, error) {
	n := len(xWin) / hidden
	byteCount := n * bytesPerToken * featureDim
	bytesBuf := resizeSlice(sc.byteFeats, byteCount)
	sc.byteFeats = bytesBuf
	sc.byteFeatsPeak = max(sc.byteFeatsPeak, byteCount)
	ctxProj := resizeSlice(sc.charCtx, n*featureDim)
	sc.charCtx = ctxProj
	sc.charCtxPeak = max(sc.charCtxPeak, n*featureDim)

	if err := h.charContext.apply(ctx, pool, ws, ctxProj, xWin, nil); err != nil {
		return nil, err
	}

	sc.ensureAttnWorkers(pool.Workers())
	buildToken := func(worker, i int) {
		ids := charsWin[i*bytesPerToken : (i+1)*bytesPerToken]
		feats := bytesBuf[i*bytesPerToken*featureDim : (i+1)*bytesPerToken*featureDim]
		buf := &sc.convBuf[worker]
		h.conv3.applyBytes(feats, buf, ids)
		h.conv5.applyBytes(feats[charDim:], buf, ids)
		row := ctxProj[i*featureDim : (i+1)*featureDim]
		for pos := range bytesPerToken {
			matrix.Add(nil, feats[pos*featureDim:(pos+1)*featureDim], row)
		}
		matrix.GeLU(feats)
	}
	if pool != nil && pool.Workers() > 1 && n >= 48 {
		chunk := max(8, (n+pool.Workers()-1)/pool.Workers())
		nChunks := (n + chunk - 1) / chunk
		pool.Parallel(nChunks, func(worker, c int) {
			t0 := c * chunk
			t1 := min(t0+chunk, n)
			for i := t0; i < t1; i++ {
				buildToken(worker, i)
			}
		})
	} else {
		for i := range n {
			buildToken(0, i)
		}
	}

	boundWork := resizeSlice(sc.boundWork, byteCount)
	sc.boundWork = boundWork
	sc.boundWorkPeak = max(sc.boundWorkPeak, byteCount)
	boundary := make([]float32, n*bytesPerToken)
	if err := h.boundary.apply(ctx, pool, ws, boundary, bytesBuf, boundWork, nil); err != nil {
		return nil, err
	}
	if !allFinite(boundary) {
		return nil, errOutput
	}
	return boundary, nil
}

func allFinite(values []float32) bool {
	for _, v := range values {
		if math.Float32bits(v)&0x7f800000 == 0x7f800000 {
			return false
		}
	}
	return true
}
