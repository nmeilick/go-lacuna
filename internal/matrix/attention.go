package matrix

// Scores64 computes each key's dot product with a 64-element query.
// Keys are stored by dimension with stride equal to the full sequence
// length, starting at the first key in the attention window.
func Scores64(dst, query, keys []float32, stride int) {
	if len(query) != 64 || stride < len(dst) || len(keys) < len(dst) || stride > (len(keys)-len(dst))/63 {
		panic("matrix: mismatched attention keys")
	}
	if activeBackend.scores64 != nil && activeBackend.scores64(dst, query, keys, stride) {
		return
	}
	clear(dst)
	for i, q := range query {
		for j, k := range keys[i*stride : i*stride+len(dst)] {
			dst[j] += q * k
		}
	}
}

// Pool64 computes the weighted sum of 64-element value rows.
func Pool64(dst, scores, values []float32) {
	if len(dst) != 64 || len(values)%64 != 0 || len(values)/64 != len(scores) {
		panic("matrix: mismatched attention values")
	}
	if len(scores) > 0 && activeBackend.pool64 != nil && activeBackend.pool64(dst, scores, values) {
		return
	}
	clear(dst)
	for i, q := range scores {
		for j, v := range values[i*64 : (i+1)*64] {
			dst[j] += q * v
		}
	}
}

const (
	attnHeadDim = 64
	attnBlockC  = 64
)

// HeadKVSize returns the number of float32 elements required to pack K, V, and
// a small non-escaping scratch header for one head of length n.
func HeadKVSize(n int) int {
	nBlocks := (n + attnBlockC - 1) / attnBlockC
	return 2*nBlocks*attnHeadDim*attnBlockC + attnHeadDim + 16
}

// PackQKVHead RoPE-rotates K into 64-byte-aligned panel-transposed FP32 blocks
// and copies V into contiguous panel blocks for one head of length n. The
// packed buffer can be shared read-only across multiple query-range workers in
// AttendQKVHeadRange.
func PackQKVHead(buf, qkv, rot []float32, n, hidden, head int) {
	b := activeBackend
	colTile := b.floatCols
	useTile := b.floatTile != nil && b.floatAccum != nil && (attnBlockC%colTile == 0)
	panel := attnBlockC
	if useTile {
		panel = colTile
	}
	panelsPerBlock := attnBlockC / panel
	nBlocks := (n + attnBlockC - 1) / attnBlockC
	kPackSize := nBlocks * attnHeadDim * attnBlockC
	aligned := alignFloatSlice64(buf, 2*kPackSize+attnHeadDim)
	kPacked := aligned[:kPackSize]
	vPacked := aligned[kPackSize : 2*kPackSize]
	kRot := aligned[2*kPackSize : 2*kPackSize+attnHeadDim]

	for blk := range nBlocks {
		kStart := blk * attnBlockC
		kEnd := min(kStart+attnBlockC, n)
		bLen := kEnd - kStart
		kDst := kPacked[blk*attnHeadDim*attnBlockC:]
		vDst := vPacked[blk*attnBlockC*attnHeadDim:]
		if bLen < attnBlockC {
			clear(kDst[:attnHeadDim*attnBlockC])
		}
		for pos := kStart; pos < kEnd; pos++ {
			step := qkv[pos*3*hidden+head:]
			b.rope(kRot, step[hidden:hidden+attnHeadDim], rot[pos*attnHeadDim:(pos+1)*attnHeadDim])
			c := pos - kStart
			pIdx := c / panel
			pOff := c % panel
			kPanel := kDst[pIdx*attnHeadDim*panel:]
			for d := range attnHeadDim {
				kPanel[d*panel+pOff] = kRot[d]
			}
			vSrc := step[2*hidden : 2*hidden+attnHeadDim]
			if panel == attnHeadDim {
				copy(vDst[c*attnHeadDim:(c+1)*attnHeadDim], vSrc)
			} else {
				for vp := range panelsPerBlock {
					copy(vDst[vp*bLen*panel+c*panel:vp*bLen*panel+(c+1)*panel], vSrc[vp*panel:(vp+1)*panel])
				}
			}
		}
	}
}

// AttendWork holds reusable per-worker tile buffers for AttendQKVHeadRange so
// passing tile pointers to indirect SIMD kernels causes zero heap escapes.
type AttendWork struct {
	qTile      [6 * attnHeadDim]float32
	oTile      [6 * attnHeadDim]float32
	scores     []float32
	scoresPeak int
}

func (w *AttendWork) ensureScores(n int) []float32 {
	if n > cap(w.scores) {
		if cap(w.scores) > 0 {
			clear(w.scores[:cap(w.scores)])
		}
		w.scores = make([]float32, n)
	} else {
		w.scores = w.scores[:n]
	}
	if n > w.scoresPeak {
		w.scoresPeak = n
	}
	return w.scores
}

// Clear zeroes the full retained capacity of all attention scratch buffers.
func (w *AttendWork) Clear() {
	if w == nil {
		return
	}
	clear(w.qTile[:])
	clear(w.oTile[:])
	clear(w.scores[:cap(w.scores)])
	w.scores = w.scores[:0]
	w.scoresPeak = 0
}

// ClearActive zeroes all scratch elements touched since the last clear.
func (w *AttendWork) ClearActive() {
	if w == nil {
		return
	}
	clear(w.qTile[:])
	clear(w.oTile[:])
	if n := min(max(len(w.scores), w.scoresPeak), cap(w.scores)); n > 0 {
		clear(w.scores[:n])
	}
	w.scores = w.scores[:0]
	w.scoresPeak = 0
}

// AttendQKVHeadRange computes L1-tiled multi-query FP32 attention using exact
// 2-pass softmax over each query's active window [wLo, wHi) for positions
// [qStart, qEnd) of one head using pre-packed K/V from PackQKVHead.
func AttendQKVHeadRange(dst, qkv, rot, packedKV []float32, work *AttendWork, n, hidden, head, windowRadius, qStart, qEnd int) {
	b := activeBackend
	colTile := b.floatCols
	useTile := b.floatTile != nil && b.floatAccum != nil && (attnBlockC%colTile == 0)
	panel := attnBlockC
	if useTile {
		panel = colTile
	}
	panelsPerBlock := attnBlockC / panel
	nBlocks := (n + attnBlockC - 1) / attnBlockC
	kPackSize := nBlocks * attnHeadDim * attnBlockC
	aligned := alignFloatSlice64(packedKV, 2*kPackSize+attnHeadDim)
	kPacked := aligned[:kPackSize]
	vPacked := aligned[kPackSize : 2*kPackSize]

	const qTileMax = 6
	rowTile := min(qTileMax, max(1, b.floatRows))
	if !useTile {
		rowTile = 1
	}

	if work == nil {
		work = &AttendWork{}
	}
	qTile := &work.qTile
	oTile := &work.oTile

	for q0 := qStart; q0 < qEnd; q0 += rowTile {
		qr := min(rowTile, qEnd-q0)
		for r := range qr {
			pos := q0 + r
			b.rope(qTile[r*attnHeadDim:(r+1)*attnHeadDim], qkv[pos*3*hidden+head:pos*3*hidden+head+attnHeadDim], rot[pos*attnHeadDim:(pos+1)*attnHeadDim])
		}

		loMin, hiMax := 0, n
		if windowRadius > 0 {
			loMin = max(0, q0-windowRadius)
			hiMax = min(n, q0+qr-1+windowRadius+1)
		}
		blkStart := loMin / attnBlockC
		blkEnd := (hiMax + attnBlockC - 1) / attnBlockC
		sStride := (blkEnd - blkStart) * attnBlockC
		scores := work.ensureScores(qr * sStride)

		// 1. S [qr, sStride] = Q_tile [qr, 64] * K_blocks [64, sStride]
		for blk := blkStart; blk < blkEnd; blk++ {
			kStart := blk * attnBlockC
			kEnd := min(kStart+attnBlockC, n)
			bLen := kEnd - kStart
			kBlock := kPacked[blk*attnHeadDim*attnBlockC:]
			sOff := (blk - blkStart) * attnBlockC
			if useTile {
				for pIdx := range panelsPerBlock {
					jt := pIdx * panel
					if jt >= bLen {
						break
					}
					rem := min(panel, bLen-jt)
					b.floatTile(&scores[sOff+jt], &qTile[0], &kBlock[pIdx*attnHeadDim*panel], attnHeadDim, sStride, qr, rem)
				}
			} else {
				for r := range qr {
					qRow := qTile[r*attnHeadDim : (r+1)*attnHeadDim]
					sRow := scores[r*sStride+sOff : r*sStride+sOff+bLen]
					clear(sRow)
					for d := range attnHeadDim {
						qv := qRow[d]
						kd := kBlock[d*attnBlockC : d*attnBlockC+bLen]
						for c := range bLen {
							sRow[c] += qv * kd[c]
						}
					}
				}
			}
		}

		// 2. Exact 2-pass FP32 softmax over each query's active window [wLo, wHi).
		spanBase := blkStart * attnBlockC
		for r := range qr {
			pos := q0 + r
			wLo, wHi := 0, n
			if windowRadius > 0 {
				wLo = max(0, pos-windowRadius)
				wHi = min(n, pos+windowRadius+1)
			}
			aLo := wLo - spanBase
			aHi := wHi - spanBase
			row := scores[r*sStride : (r+1)*sStride]
			if aLo > 0 {
				clear(row[:aLo])
			}
			b.softmax(row[aLo:aHi])
			if aHi < sStride {
				clear(row[aHi:])
			}
		}

		// 3. O_tile [qr, 64] = sum_blk P_blk [qr, bLen] * V_blk [bLen, 64]
		clear(oTile[:qr*attnHeadDim])
		for blk := blkStart; blk < blkEnd; blk++ {
			kStart := blk * attnBlockC
			kEnd := min(kStart+attnBlockC, n)
			bLen := kEnd - kStart
			vBlock := vPacked[blk*attnBlockC*attnHeadDim:]
			sOff := (blk - blkStart) * attnBlockC
			if useTile {
				for vp := range panelsPerBlock {
					jt := vp * panel
					b.floatAccum(&oTile[jt], &scores[sOff], &vBlock[vp*bLen*panel], bLen, sStride, attnHeadDim, qr, panel)
				}
			} else {
				for r := range qr {
					pos := q0 + r
					wLo, wHi := 0, n
					if windowRadius > 0 {
						wLo = max(0, pos-windowRadius)
						wHi = min(n, pos+windowRadius+1)
					}
					cLo := max(0, wLo-kStart)
					cHi := min(bLen, wHi-kStart)
					if cLo >= cHi {
						continue
					}
					sRow := scores[r*sStride+sOff : r*sStride+sOff+bLen]
					oRow := oTile[r*attnHeadDim : (r+1)*attnHeadDim]
					for c := cLo; c < cHi; c++ {
						pv := sRow[c]
						vr := vBlock[c*attnHeadDim : (c+1)*attnHeadDim]
						for d := range attnHeadDim {
							oRow[d] += pv * vr[d]
						}
					}
				}
			}
		}

		// 4. Write normalized output directly to dst[pos*hidden + head :][:64].
		for r := range qr {
			copy(dst[(q0+r)*hidden+head:(q0+r)*hidden+head+attnHeadDim], oTile[r*attnHeadDim:(r+1)*attnHeadDim])
		}
	}
}

// AttendQKVHead packs K/V into scratch and runs AttendQKVHeadRange across [0, n).
func AttendQKVHead(dst, qkv, rot, scratch []float32, work *AttendWork, n, hidden, head, windowRadius int) []float32 {
	need := HeadKVSize(n)
	if cap(scratch) < need {
		if cap(scratch) > 0 {
			clear(scratch[:cap(scratch)])
		}
		scratch = make([]float32, need)
	} else {
		scratch = scratch[:need]
	}
	PackQKVHead(scratch, qkv, rot, n, hidden, head)
	AttendQKVHeadRange(dst, qkv, rot, scratch, work, n, hidden, head, windowRadius, 0, n)
	return scratch
}
