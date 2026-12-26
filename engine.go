// Package lacuna detects secrets in text using local CPU inference. Engines
// share immutable weights. Scopes isolate reusable evidence by conversation.
// Use Protect for policy and replacement or Analyze to combine detectors.
package lacuna

import (
	"container/list"
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/nmeilick/go-lacuna/internal/detect"
	"github.com/nmeilick/go-lacuna/internal/encoder"
	"github.com/nmeilick/go-lacuna/internal/matrix"
	"github.com/nmeilick/go-lacuna/labels"
)

var (
	// ErrInvalid indicates invalid UTF-8 or an invalid configuration.
	ErrInvalid = errors.New("lacuna: invalid input")
	// ErrLimit means the operation cannot fit within a fixed resource limit.
	ErrLimit = errors.New("lacuna: input exceeds limit")
	// ErrClosed indicates that the scope or its engine has been closed.
	ErrClosed = errors.New("lacuna: closed")
	// ErrBusy indicates transient overload. No partial result is safe to send.
	ErrBusy = errors.New("lacuna: busy")
	// ErrInference indicates that the full detection result could not be established.
	ErrInference = errors.New("lacuna: incomplete inference")
)

const (
	// MaxUnits bounds the number of input units in one analysis.
	MaxUnits = 4096
	// MaxInputBytes includes every supplied context prefix.
	MaxInputBytes = 16 << 20
	maxSpans      = detect.MaxSpans
)

// Limits bounds shared resources. Zero selects the documented default.
type Limits struct {
	Workers    int           // Intra-op worker threads, default physical CPU count (up to 32).
	CacheBytes int           // Approximate evidence storage, default 32 MiB, maximum 1 GiB.
	Scopes     int           // Live scopes, default 256, maximum 4096.
	Queue      int           // Concurrent analyses and separately open vaults, default 64, maximum 512.
	Timeout    time.Duration // Analysis deadline, default one minute, maximum ten minutes.
}

func (l *Limits) defaults() error {
	if l.Workers == 0 {
		l.Workers = matrix.DefaultWorkers()
	}
	if l.CacheBytes == 0 {
		l.CacheBytes = 32 << 20
	}
	if l.Scopes == 0 {
		l.Scopes = 256
	}
	if l.Queue == 0 {
		l.Queue = 64
	}
	if l.Timeout == 0 {
		l.Timeout = time.Minute
	}
	if l.Workers < 1 || l.Workers > 32 || l.CacheBytes < 4096 || l.CacheBytes > 1<<30 || l.Scopes < 1 || l.Scopes > 4096 || l.Queue < 1 || l.Queue > 512 || l.Timeout < 0 || l.Timeout > 10*time.Minute {
		return ErrInvalid
	}
	return nil
}

// Unit is one complete text with optional surrounding context used for detection only.
type Unit struct{ Text, Context string }

// Span describes a finding in the original text using half-open UTF-8 byte offsets.
type Span = detect.Span

// Evidence contains all detected spans. Unlocated means at least one warning
// could not be localized. Masking only the reported ranges would be unsafe.
type Evidence = detect.Evidence

// ValidLabel reports whether the engine recognizes this category.
func ValidLabel(label string) bool { return labels.Valid(label) }

// Stats counts work across the engine without disclosing any inputs or keys.
type Stats struct {
	UnitHits, WindowHits, Inferences   uint64
	CacheBytes, Active, Scopes, Vaults int
}

// Engine owns one immutable model, the shared work limits and scoped caches.
type Engine struct {
	limits                           Limits
	detector                         *detect.Detector
	model                            detect.Model
	enc                              *encoder.Model
	batchModel                       detect.BatchModel // non-nil for batch-capable models (encoder.Model or test doubles)
	execBatch                        func(context.Context, []detect.EncodedWindow) ([]Evidence, []error, error)
	pool                             *matrix.Pool
	scratch                          *encoder.Scratch
	batch                            windowBatcher // dynamic cross-request batcher over shared pool+scratch
	workers                          chan struct{} // fallback semaphore for non-encoder test models
	vaults                           chan struct{}
	mu                               sync.Mutex
	closed                           bool
	drained                          chan struct{}
	scopes                           map[*scopeState]struct{}
	cache                            evidenceCache
	active, bytes                    int
	unitHits, windowHits, inferences atomic.Uint64
}

// Scope is an isolated conversation or case. Call Close when retiring it.
type Scope struct{ *scopeState }

type scopeState struct {
	e       *Engine
	ctx     context.Context
	cancel  context.CancelFunc
	entries list.List
	flights map[cacheKey]*flight
	active  int
}

func newEngine(l Limits, d *detect.Detector, m detect.Model) *Engine {
	e := &Engine{
		limits:   l,
		detector: d,
		model:    m,
		cache:    newCache(l.CacheBytes),
		workers:  make(chan struct{}, l.Workers),
		vaults:   make(chan struct{}, l.Queue),
		scopes:   make(map[*scopeState]struct{}),
		drained:  make(chan struct{}),
	}
	if enc, ok := m.(*encoder.Model); ok {
		e.enc = enc
		e.pool = matrix.NewPool(l.Workers)
		e.scratch = &encoder.Scratch{}
		e.batchModel = encoderBatchRunner{enc: e.enc, pool: e.pool, scratch: e.scratch}
	} else if bm, ok := m.(detect.BatchModel); ok {
		e.batchModel = bm
	}
	if e.batchModel != nil {
		e.execBatch = func(ctx context.Context, wins []detect.EncodedWindow) ([]Evidence, []error, error) {
			return e.detector.WindowBatch(ctx, wins, e.batchModel)
		}
	}
	return e
}

// encoderBatchRunner bridges encoder.Model + Engine's shared Pool & Scratch to
// detect.BatchModel. Exclusivity is guaranteed by windowBatcher.executeBatchLeader.
type encoderBatchRunner struct {
	enc     *encoder.Model
	pool    *matrix.Pool
	scratch *encoder.Scratch
}

func (r encoderBatchRunner) RunBatch(
	ctx context.Context,
	ids [][]int,
	chars [][]int,
	needSpan func(rubric [4]float32) bool,
	decode func(win int, rubric [4]float32, emissions []float32, boundary func() ([]float32, error)) error,
) error {
	wins := make([]encoder.WindowInput, len(ids))
	for i := range ids {
		wins[i] = encoder.WindowInput{IDs: ids[i], Chars: chars[i]}
	}
	return r.enc.RunBatch(ctx, r.pool, r.scratch, wins, needSpan, decode)
}

// Stats returns a snapshot of resource use and cumulative work.
func (e *Engine) Stats() Stats {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.cache.expire(time.Now())
	return Stats{UnitHits: e.unitHits.Load(), WindowHits: e.windowHits.Load(), Inferences: e.inferences.Load(),
		CacheBytes: e.cache.bytes, Active: e.active, Scopes: len(e.scopes), Vaults: len(e.vaults)}
}

// NewScope creates a private cache without relying on caller-supplied identifiers.
func (e *Engine) NewScope() (*Scope, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, ErrClosed
	}
	if len(e.scopes) >= e.limits.Scopes {
		return nil, ErrBusy
	}
	ctx, cancel := context.WithCancel(context.Background())
	s := &scopeState{e: e, ctx: ctx, cancel: cancel, flights: make(map[cacheKey]*flight)}
	e.scopes[s] = struct{}{}
	return &Scope{s}, nil
}

// Close forgets cached findings and cancels work in this scope. It is idempotent.
func (s *Scope) Close() {
	s.e.mu.Lock()
	defer s.e.mu.Unlock()
	s.closeLocked()
}
func (s *scopeState) closeLocked() {
	s.cancel()
	for s.entries.Len() > 0 {
		s.e.cache.remove(s.entries.Front().Value.(*entry))
	}
	delete(s.e.scopes, s)
}

// Close cancels all scopes and waits for active analyses. After a deadline
// the engine stays closed. A later Close can wait for completion.
func (e *Engine) Close(ctx context.Context) error {
	e.mu.Lock()
	if !e.closed {
		e.closed = true
		for s := range e.scopes {
			s.closeLocked()
		}
		if e.active == 0 {
			e.releaseLocked()
		}
	}
	e.mu.Unlock()
	select {
	case <-e.drained:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (e *Engine) releaseLocked() {
	e.cache.index = nil
	e.detector = nil
	e.model = nil
	e.enc = nil
	e.batchModel = nil
	e.execBatch = nil
	if e.scratch != nil {
		e.scratch.Clear()
		e.scratch = nil
	}
	if e.pool != nil {
		pool := e.pool
		e.pool = nil
		// Close pool outside lock risk? No caller can enter once e.closed && e.active == 0,
		// and pool workers never acquire e.mu.
		pool.Close()
	}
	close(e.drained)
}

// Analyze returns independent results in input order or no results on error.
// Callers must leave the input unchanged until the call returns.
func (s *Scope) Analyze(ctx context.Context, in []Unit) ([]Evidence, error) {
	return s.analyze(ctx, in, false)
}

// AnalyzePriority also admits trusted high-priority callers to reserved queue slots.
func (s *Scope) AnalyzePriority(ctx context.Context, in []Unit) ([]Evidence, error) {
	return s.analyze(ctx, in, true)
}

func (s *scopeState) analyze(ctx context.Context, in []Unit, priority bool) ([]Evidence, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(in) > MaxUnits {
		return nil, ErrLimit
	}
	size := 0
	for _, u := range in {
		if len(u.Text) > MaxInputBytes-size || len(u.Context) > MaxInputBytes-size-len(u.Text) {
			return nil, ErrLimit
		}
		size += len(u.Text) + len(u.Context)
	}
	e := s.e
	e.mu.Lock()
	if e.closed || s.ctx.Err() != nil {
		e.mu.Unlock()
		return nil, ErrClosed
	}
	capacity := e.limits.Queue
	byteBudget := 256 << 20
	if !priority {
		capacity -= capacity / 8
		byteBudget -= byteBudget / 8
	}
	if e.active >= capacity || e.bytes+size > byteBudget || s.active >= min(16, e.limits.Queue) {
		e.mu.Unlock()
		return nil, ErrBusy
	}
	e.active++
	s.active++
	e.bytes += size
	e.mu.Unlock()
	defer func() {
		e.mu.Lock()
		defer e.mu.Unlock()
		e.active--
		s.active--
		e.bytes -= size
		if e.closed && e.active == 0 {
			e.releaseLocked()
		}
	}()
	callerCtx := ctx
	ctx, cancel := context.WithTimeout(ctx, e.limits.Timeout)
	defer cancel()
	stop := context.AfterFunc(s.ctx, cancel)
	defer stop()
	for _, u := range in {
		if !utf8.ValidString(u.Text) || !utf8.ValidString(u.Context) {
			return nil, ErrInvalid
		}
	}
	a := s.begin()
	out, err := a.analyzeUnits(ctx, in)
	if s.ctx.Err() != nil && callerCtx.Err() == nil {
		return nil, ErrClosed
	}
	if err != nil {
		return nil, err
	}
	if s.ctx.Err() != nil {
		return nil, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}
