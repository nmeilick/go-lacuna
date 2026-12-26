package lacuna

import (
	"container/list"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding"
	"encoding/binary"
	"errors"
	"hash"
	"slices"
	"time"
	"unsafe"

	"github.com/nmeilick/go-lacuna/internal/detect"
)

// maxBatchTokens caps one ragged packed forward pass so multi-window logs
// (e.g. 9 windows / 2,576 tokens) run in a single pass while huge documents
// yield the engine compute slot between batches to keep short callers responsive.
const maxBatchTokens = 4096

// Cache ownership never crosses scopes, even on an exact match. The engine
// owns eviction so adding scopes cannot multiply its memory budget.
type scopedKey struct {
	owner *scopeState
	key   cacheKey
}

type evidenceCache struct {
	index               map[scopedKey]*entry
	ipadState           []byte
	opadState           []byte
	probation, frequent list.List
	bytes, hot, limit   int
}
type cacheKey [32]byte
type entry struct {
	scopedKey
	value        Evidence
	expiry       time.Time
	size         int
	hot          bool
	elem, member *list.Element
}
type flight struct {
	done  chan struct{}
	value Evidence
	err   error
}

func newCache(limit int) evidenceCache {
	var key [32]byte
	rand.Read(key[:])
	var ipad, opad [64]byte
	for i := range 64 {
		var k byte
		if i < len(key) {
			k = key[i]
		}
		ipad[i] = k ^ 0x36
		opad[i] = k ^ 0x5c
	}
	h := sha256.New()
	bm := h.(encoding.BinaryMarshaler)
	h.Write(ipad[:])
	ipadState, _ := bm.MarshalBinary()
	h.Reset()
	h.Write(opad[:])
	opadState, _ := bm.MarshalBinary()
	clear(key[:])
	clear(ipad[:])
	clear(opad[:])

	return evidenceCache{
		index:     make(map[scopedKey]*entry),
		ipadState: ipadState,
		opadState: opadState,
		limit:     limit,
	}
}

// Keep the keyed hash state local to one sequential analysis. Neither survives
// in a pool where it could retain text after the caller is done.
type analysis struct {
	*scopeState
	h         hash.Hash
	unmarshal encoding.BinaryUnmarshaler
	ipadState []byte
	opadState []byte
	header    [9]byte
	inner     [32]byte
	key       cacheKey
}

func (s *scopeState) begin() *analysis {
	h := sha256.New()
	return &analysis{
		scopeState: s,
		h:          h,
		unmarshal:  h.(encoding.BinaryUnmarshaler),
		ipadState:  s.e.cache.ipadState,
		opadState:  s.e.cache.opadState,
	}
}

func stringBytes(s string) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice(unsafe.StringData(s), len(s))
}

// digest computes exact RFC 2104 HMAC-SHA256 using precomputed ipad/opad
// midstates and zero-copy read-only views into the input strings.
func (a *analysis) digest(u Unit, window bool) cacheKey {
	_ = a.unmarshal.UnmarshalBinary(a.ipadState)
	a.header[0] = 0
	if window {
		a.header[0] = 1
	}
	binary.LittleEndian.PutUint64(a.header[1:], uint64(len(u.Context)))
	a.h.Write(a.header[:])
	if len(u.Context) > 0 {
		a.h.Write(stringBytes(u.Context))
	}
	if len(u.Text) > 0 {
		a.h.Write(stringBytes(u.Text))
	}
	a.h.Sum(a.inner[:0])

	_ = a.unmarshal.UnmarshalBinary(a.opadState)
	a.h.Write(a.inner[:])
	a.h.Sum(a.key[:0])
	return a.key
}

func (c *evidenceCache) remove(v *entry) {
	if v.hot {
		c.frequent.Remove(v.elem)
		c.hot -= v.size
	} else {
		c.probation.Remove(v.elem)
	}
	v.owner.entries.Remove(v.member)
	delete(c.index, v.scopedKey)
	c.bytes -= v.size
}

func (c *evidenceCache) lookupAt(s *scopeState, k cacheKey, now time.Time) (Evidence, bool) {
	v := c.index[scopedKey{s, k}]
	if v == nil {
		return Evidence{}, false
	}
	if !now.Before(v.expiry) {
		c.remove(v)
		return Evidence{}, false
	}
	v.expiry = now.Add(10 * time.Minute)
	if v.hot {
		c.frequent.MoveToFront(v.elem)
	} else {
		c.probation.Remove(v.elem)
		v.hot = true
		v.elem = c.frequent.PushFront(v)
		c.hot += v.size
		// Preserve space for new entries even after a long run of hits.
		for c.hot > c.limit/4*3 {
			old := c.frequent.Back().Value.(*entry)
			c.frequent.Remove(old.elem)
			c.hot -= old.size
			old.hot = false
			old.elem = c.probation.PushFront(old)
		}
	}
	return v.value, true
}

// Reclaim inactive entries as new work arrives. Also check each hit since a
// demoted entry can have an earlier expiry than its neighbors.
func (c *evidenceCache) expire(now time.Time) {
	for _, l := range []*list.List{&c.probation, &c.frequent} {
		for tail := l.Back(); tail != nil; tail = l.Back() {
			v := tail.Value.(*entry)
			if now.Before(v.expiry) {
				break
			}
			c.remove(v)
		}
	}
}

func (c *evidenceCache) putAt(s *scopeState, k cacheKey, value Evidence, now time.Time) {
	c.expire(now)
	size := 416 + cap(value.Spans)*48
	if size > c.limit/4 {
		return
	}
	if old := c.index[scopedKey{s, k}]; old != nil {
		c.remove(old)
	}
	for c.bytes+size > c.limit {
		c.remove(c.probation.Back().Value.(*entry))
	}
	v := &entry{scopedKey: scopedKey{s, k}, value: value, expiry: now.Add(10 * time.Minute), size: size}
	v.elem = c.probation.PushFront(v)
	v.member = s.entries.PushFront(v)
	c.index[v.scopedKey] = v
	c.bytes += size
}

func clone(v Evidence) Evidence {
	if len(v.Spans) > 0 {
		v.Spans = slices.Clone(v.Spans)
	} else {
		v.Spans = nil
	}
	return v
}

func normalizeErr(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if errors.Is(err, detect.ErrLimit) {
		return ErrLimit
	}
	if errors.Is(err, ErrLimit) || errors.Is(err, ErrClosed) ||
		errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	return ErrInference
}

// analyzeUnits evaluates all input units using one batched cache lookup on hits
// and ragged multi-window packing across all uncached units on misses.
func (a *analysis) analyzeUnits(ctx context.Context, in []Unit) ([]Evidence, error) {
	if len(in) == 0 {
		return make([]Evidence, 0), nil
	}
	e := a.e
	out := make([]Evidence, len(in))

	var stackKeys [128]cacheKey
	var unitKeys []cacheKey
	if len(in) <= len(stackKeys) {
		unitKeys = stackKeys[:len(in)]
	} else {
		unitKeys = make([]cacheKey, len(in))
	}
	for i, u := range in {
		unitKeys[i] = a.digest(u, false)
	}

	// Fast single-lock cache sweep across the entire unit slice.
	var stackDone [128]bool
	var done []bool
	if len(in) <= len(stackDone) {
		done = stackDone[:len(in)]
	} else {
		done = make([]bool, len(in))
	}

	var hits uint64
	unresolved := 0
	now := time.Now()
	e.mu.Lock()
	if a.ctx.Err() != nil {
		e.mu.Unlock()
		return nil, ErrClosed
	}
	for i := range in {
		if v, ok := e.cache.lookupAt(a.scopeState, unitKeys[i], now); ok {
			out[i] = clone(v)
			done[i] = true
			hits++
		}
	}
	e.mu.Unlock()
	if hits > 0 {
		e.unitHits.Add(hits)
	}

	for i := range in {
		if !done[i] {
			unresolved++
		}
	}
	if unresolved == 0 {
		totalSpans := 0
		for i := range out {
			totalSpans += len(out[i].Spans)
			if totalSpans > maxSpans {
				return nil, ErrLimit
			}
		}
		return out, nil
	}

	// Resolve remaining units with deduplication, concurrent flight sharing,
	// and ragged multi-window packing.
	for unresolved > 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		type pendingUnit struct {
			key     cacheKey
			unit    Unit
			indices []int
			f       *flight
		}
		var owned []pendingUnit
		ownedByKey := make(map[cacheKey]int)
		type waitedFlight struct {
			key     cacheKey
			f       *flight
			indices []int
		}
		var waited []waitedFlight
		waitedByKey := make(map[cacheKey]int)

		var lateHits uint64
		now = time.Now()
		e.mu.Lock()
		if a.ctx.Err() != nil {
			e.mu.Unlock()
			return nil, ErrClosed
		}
		for i, u := range in {
			if done[i] {
				continue
			}
			k := unitKeys[i]
			if v, ok := e.cache.lookupAt(a.scopeState, k, now); ok {
				out[i] = clone(v)
				done[i] = true
				unresolved--
				lateHits++
				continue
			}
			if idx, ok := ownedByKey[k]; ok {
				owned[idx].indices = append(owned[idx].indices, i)
				continue
			}
			if idx, ok := waitedByKey[k]; ok {
				waited[idx].indices = append(waited[idx].indices, i)
				continue
			}
			if f := a.flights[k]; f != nil {
				waitedByKey[k] = len(waited)
				waited = append(waited, waitedFlight{key: k, f: f, indices: []int{i}})
				continue
			}
			f := &flight{done: make(chan struct{})}
			a.flights[k] = f
			ownedByKey[k] = len(owned)
			owned = append(owned, pendingUnit{key: k, unit: u, indices: []int{i}, f: f})
		}
		e.mu.Unlock()
		if lateHits > 0 {
			e.unitHits.Add(lateHits)
		}

		// Evaluate all units owned by this goroutine in packed batches, preserving
		// per-unit error isolation so one oversized or failing unit never poisons
		// unrelated concurrent waiters in the same scope.
		if len(owned) > 0 {
			ownedUnits := make([]Unit, len(owned))
			for i := range owned {
				ownedUnits[i] = owned[i].unit
			}
			results, uErrs := a.computeOwnedUnits(ctx, ownedUnits)

			now = time.Now()
			var firstErr error
			e.mu.Lock()
			closed := a.ctx.Err() != nil
			for i := range owned {
				uErr := normalizeErr(ctx, uErrs[i])
				if closed {
					uErr = ErrClosed
				}
				var ev Evidence
				if uErr == nil {
					ev = results[i]
					if len(ev.Spans) > maxSpans {
						uErr = ErrLimit
					}
				}
				if uErr == nil {
					owned[i].f.value = ev
					e.cache.putAt(a.scopeState, owned[i].key, ev, now)
				} else if firstErr == nil || (ctx.Err() == nil && errors.Is(firstErr, context.Canceled) && !errors.Is(uErr, context.Canceled)) {
					firstErr = uErr
				}
				owned[i].f.err = uErr
				delete(a.flights, owned[i].key)
				close(owned[i].f.done)
			}
			e.mu.Unlock()

			if firstErr != nil {
				return nil, firstErr
			}
			for i := range owned {
				for _, idx := range owned[i].indices {
					out[idx] = clone(owned[i].f.value)
					done[idx] = true
					unresolved--
				}
			}
		}

		// Wait for any units already in flight from concurrent goroutines.
		for _, w := range waited {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-w.f.done:
				if errors.Is(w.f.err, context.Canceled) || errors.Is(w.f.err, context.DeadlineExceeded) {
					// Original leader canceled; loop to claim or re-check cache.
					continue
				}
				if w.f.err != nil {
					return nil, w.f.err
				}
				for _, idx := range w.indices {
					out[idx] = clone(w.f.value)
					done[idx] = true
					unresolved--
				}
			}
		}
	}

	totalSpans := 0
	for i := range out {
		totalSpans += len(out[i].Spans)
		if totalSpans > maxSpans {
			return nil, ErrLimit
		}
	}
	return out, nil
}

// computeOwnedUnits plans and packs all windows for a deduplicated set of
// uncached units into ragged batches, isolating errors per unit.
func (a *analysis) computeOwnedUnits(ctx context.Context, units []Unit) ([]Evidence, []error) {
	d := a.e.detector
	out := make([]Evidence, len(units))
	errs := make([]error, len(units))
	finished := make([]bool, len(units))

	// Phase A: context-prefixed short units (combined window first; ambiguous
	// findings fall through to bare body scanning while retaining warnings).
	type ctxPlan struct {
		unitIdx int
		pw      detect.PlannedWindow
	}
	var ctxPlans []ctxPlan
	for i, u := range units {
		if u.Text == "" {
			finished[i] = true
			continue
		}
		if pw, ok := d.PlanContext(u.Text, u.Context); ok {
			ctxPlans = append(ctxPlans, ctxPlan{unitIdx: i, pw: pw})
		}
	}
	if len(ctxPlans) > 0 {
		wins := make([]detect.EncodedWindow, len(ctxPlans))
		for i, cp := range ctxPlans {
			wins[i] = cp.pw.Window
		}
		evs, wErrs := a.evalWindows(ctx, wins)
		for i, cp := range ctxPlans {
			if wErrs[i] != nil {
				errs[cp.unitIdx] = wErrs[i]
				finished[cp.unitIdx] = true
				continue
			}
			ambiguous, err := detect.Rebase(&out[cp.unitIdx], evs[i], cp.pw.Offset)
			if err != nil {
				errs[cp.unitIdx] = err
				finished[cp.unitIdx] = true
				continue
			}
			if !ambiguous {
				detect.Finalize(&out[cp.unitIdx])
				finished[cp.unitIdx] = true
			}
		}
	}

	// Phase B: plan bare-body windows for all remaining units and evaluate them
	// together in packed ragged batches.
	type bodySlice struct {
		unitIdx  int
		startWin int
		plans    []detect.PlannedWindow
	}
	var slicesInfo []bodySlice
	var allWins []detect.EncodedWindow
	for i, u := range units {
		if finished[i] {
			continue
		}
		plans := d.PlanBody(u.Text)
		slicesInfo = append(slicesInfo, bodySlice{unitIdx: i, startWin: len(allWins), plans: plans})
		for _, pw := range plans {
			allWins = append(allWins, pw.Window)
		}
	}
	if len(allWins) > 0 {
		evs, wErrs := a.evalWindows(ctx, allWins)
		for _, bs := range slicesInfo {
			for k, pw := range bs.plans {
				if wErrs[bs.startWin+k] != nil {
					errs[bs.unitIdx] = wErrs[bs.startWin+k]
					break
				}
				if _, err := detect.Rebase(&out[bs.unitIdx], evs[bs.startWin+k], pw.Offset); err != nil {
					errs[bs.unitIdx] = err
					break
				}
			}
			if errs[bs.unitIdx] == nil {
				detect.Finalize(&out[bs.unitIdx])
			}
		}
	}
	return out, errs
}

// evalWindows resolves a slice of planned windows against the scope's window
// cache, joins concurrent window flights, and runs all unique misses through
// ragged packed inference in bounded token chunks while isolating errors per window.
func (a *analysis) evalWindows(ctx context.Context, wins []detect.EncodedWindow) ([]Evidence, []error) {
	if len(wins) == 0 {
		return nil, nil
	}
	e := a.e
	out := make([]Evidence, len(wins))
	winErrs := make([]error, len(wins))
	done := make([]bool, len(wins))
	keys := make([]cacheKey, len(wins))
	for i := range wins {
		keys[i] = a.digest(Unit{Text: wins[i].Text}, true)
	}
	unresolved := len(wins)

	for unresolved > 0 {
		if err := ctx.Err(); err != nil {
			for i := range wins {
				if !done[i] {
					winErrs[i] = err
				}
			}
			return out, winErrs
		}
		type ownedWin struct {
			key     cacheKey
			win     detect.EncodedWindow
			indices []int
			f       *flight
		}
		var owned []ownedWin
		ownedByKey := make(map[cacheKey]int)
		type waitedWin struct {
			f       *flight
			indices []int
		}
		var waited []waitedWin
		waitedByKey := make(map[cacheKey]int)

		var winHits uint64
		now := time.Now()
		e.mu.Lock()
		if a.ctx.Err() != nil {
			e.mu.Unlock()
			for i := range wins {
				if !done[i] {
					winErrs[i] = ErrClosed
				}
			}
			return out, winErrs
		}
		for i := range wins {
			if done[i] {
				continue
			}
			k := keys[i]
			if v, ok := e.cache.lookupAt(a.scopeState, k, now); ok {
				out[i] = clone(v)
				done[i] = true
				unresolved--
				winHits++
				continue
			}
			if idx, ok := ownedByKey[k]; ok {
				owned[idx].indices = append(owned[idx].indices, i)
				continue
			}
			if idx, ok := waitedByKey[k]; ok {
				waited[idx].indices = append(waited[idx].indices, i)
				continue
			}
			if f := a.flights[k]; f != nil {
				waitedByKey[k] = len(waited)
				waited = append(waited, waitedWin{f: f, indices: []int{i}})
				continue
			}
			f := &flight{done: make(chan struct{})}
			a.flights[k] = f
			ownedByKey[k] = len(owned)
			owned = append(owned, ownedWin{key: k, win: wins[i], indices: []int{i}, f: f})
		}
		e.mu.Unlock()
		if winHits > 0 {
			e.windowHits.Add(winHits)
		}

		if len(owned) > 0 {
			// Encode each owned window independently so one invalid window never
			// poisons valid windows belonging to concurrent waiters.
			encWins := make([]detect.EncodedWindow, len(owned))
			ownedErrs := make([]error, len(owned))
			validIdx := make([]int, 0, len(owned))
			for i := range owned {
				encWins[i] = owned[i].win
				if err := e.detector.Encode(&encWins[i]); err != nil {
					ownedErrs[i] = normalizeErr(ctx, err)
					continue
				}
				validIdx = append(validIdx, i)
			}

			results := make([]Evidence, len(owned))
			// Pack valid windows into ragged chunks up to maxBatchTokens tokens;
			// errors in a later chunk never discard valid earlier chunks.
			for start := 0; start < len(validIdx); {
				tokSum := 0
				end := start
				for end < len(validIdx) {
					n := encWins[validIdx[end]].TokenCount()
					if end > start && tokSum+n > maxBatchTokens {
						break
					}
					tokSum += n
					end++
				}
				chunk := make([]detect.EncodedWindow, end-start)
				for j := start; j < end; j++ {
					chunk[j-start] = encWins[validIdx[j]]
				}
				evs, wErrs, err := a.runWindowChunk(ctx, chunk)
				if err != nil {
					nErr := normalizeErr(ctx, err)
					for j := start; j < end; j++ {
						ownedErrs[validIdx[j]] = nErr
					}
					// Mark unexecuted later chunks as canceled (unless scope closed or
					// deadline expired) so concurrent waiters retry them cleanly instead
					// of inheriting an inference error from a different chunk.
					unrunErr := context.Canceled
					if errors.Is(nErr, ErrClosed) || errors.Is(nErr, context.Canceled) || errors.Is(nErr, context.DeadlineExceeded) {
						unrunErr = nErr
					}
					for j := end; j < len(validIdx); j++ {
						ownedErrs[validIdx[j]] = unrunErr
					}
					break
				}
				for j := start; j < end; j++ {
					if wErrs[j-start] != nil {
						ownedErrs[validIdx[j]] = normalizeErr(ctx, wErrs[j-start])
					} else {
						results[validIdx[j]] = evs[j-start]
					}
				}
				start = end
			}

			now = time.Now()
			e.mu.Lock()
			closed := a.ctx.Err() != nil
			for i := range owned {
				wErr := ownedErrs[i]
				if closed {
					wErr = ErrClosed
				}
				var ev Evidence
				if wErr == nil {
					ev = results[i]
					if len(ev.Spans) > maxSpans {
						wErr = ErrLimit
					}
				}
				if wErr == nil {
					owned[i].f.value = ev
					e.cache.putAt(a.scopeState, owned[i].key, ev, now)
				}
				owned[i].f.err = wErr
				delete(a.flights, owned[i].key)
				close(owned[i].f.done)
			}
			e.mu.Unlock()

			for i := range owned {
				for _, idx := range owned[i].indices {
					if owned[i].f.err != nil {
						winErrs[idx] = owned[i].f.err
					} else {
						out[idx] = clone(owned[i].f.value)
					}
					done[idx] = true
					unresolved--
				}
			}
		}

		for _, w := range waited {
			select {
			case <-ctx.Done():
				err := ctx.Err()
				for i := range wins {
					if !done[i] {
						winErrs[i] = err
					}
				}
				return out, winErrs
			case <-w.f.done:
				if errors.Is(w.f.err, context.Canceled) || errors.Is(w.f.err, context.DeadlineExceeded) {
					continue
				}
				for _, idx := range w.indices {
					if w.f.err != nil {
						winErrs[idx] = w.f.err
					} else {
						out[idx] = clone(w.f.value)
					}
					done[idx] = true
					unresolved--
				}
			}
		}
	}
	return out, winErrs
}

func (a *analysis) runWindowChunk(ctx context.Context, chunk []detect.EncodedWindow) ([]Evidence, []error, error) {
	e := a.e
	if e.batchModel != nil {
		return e.runBatchedWindows(ctx, chunk)
	}

	// Fallback path for non-encoder test models implementing detect.Model.
	res := make([]Evidence, len(chunk))
	errs := make([]error, len(chunk))
	for i := range chunk {
		select {
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		case e.workers <- struct{}{}:
		}
		if err := ctx.Err(); err != nil {
			<-e.workers
			return nil, nil, err
		}
		e.inferences.Add(1)
		ev, err := e.detector.Window(ctx, chunk[i].Text, e.model)
		<-e.workers
		if err != nil {
			if ctx.Err() != nil {
				return nil, nil, ctx.Err()
			}
			errs[i] = err
			continue
		}
		res[i] = ev
	}
	return res, errs, nil
}
