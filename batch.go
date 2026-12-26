package lacuna

import (
	"context"
	"sync"
	"sync/atomic"

	"github.com/nmeilick/go-lacuna/internal/detect"
)

// batchRequest represents one caller's pre-encoded window chunk submitted to
// the engine's cross-request dynamic batcher.
type batchRequest struct {
	ctx      context.Context
	windows  []detect.EncodedWindow
	tokens   int
	res      []Evidence
	winErrs  []error
	batchErr error
	done     chan struct{}
	promote  chan struct{}
	claimed  bool // true once removed from queue into a batch or promoted as leader
	promoted bool // true if leadership of windowBatcher.running was handed to this request
}

// windowBatcher dynamically combines uncached window chunks from concurrent
// Analyze callers into a single ragged RunBatch pass without spawning
// background goroutines or adding latency to isolated single-caller requests.
//
// When idle, the first arriving caller becomes leader immediately. Callers that
// arrive while a batch is executing enqueue and are swept together into the
// next combined batch (up to maxBatchTokens) via FIFO leader handoff.
type windowBatcher struct {
	mu      sync.Mutex
	running bool
	queue   []*batchRequest
}

func (b *windowBatcher) removeLocked(target *batchRequest) {
	for i, req := range b.queue {
		if req == target {
			copy(b.queue[i:], b.queue[i+1:])
			b.queue[len(b.queue)-1] = nil
			b.queue = b.queue[:len(b.queue)-1]
			return
		}
	}
}

// handoffOrStop transfers execution leadership to the first live waiter in the
// queue, discarding any already-canceled waiters, or marks the batcher idle.
func (b *windowBatcher) handoffOrStop() {
	b.mu.Lock()
	for len(b.queue) > 0 {
		next := b.queue[0]
		copy(b.queue, b.queue[1:])
		b.queue[len(b.queue)-1] = nil
		b.queue = b.queue[:len(b.queue)-1]
		next.claimed = true
		if err := next.ctx.Err(); err != nil {
			next.batchErr = err
			close(next.done)
			continue
		}
		next.promoted = true
		next.promote <- struct{}{}
		b.mu.Unlock()
		return
	}
	b.running = false
	b.mu.Unlock()
}

// runBatchedWindows submits a caller's pre-encoded chunk to the engine's
// dynamic batcher and returns per-window evidence and per-window errors.
func (e *Engine) runBatchedWindows(ctx context.Context, chunk []detect.EncodedWindow) ([]Evidence, []error, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	tokens := 0
	for i := range chunk {
		tokens += chunk[i].TokenCount()
	}
	req := &batchRequest{
		ctx:     ctx,
		windows: chunk,
		tokens:  tokens,
		done:    make(chan struct{}),
		promote: make(chan struct{}, 1),
	}

	e.batch.mu.Lock()
	if !e.batch.running {
		e.batch.running = true
		req.claimed = true
		e.batch.mu.Unlock()
		return e.executeBatchLeader(req)
	}
	e.batch.queue = append(e.batch.queue, req)
	e.batch.mu.Unlock()

	select {
	case <-req.done:
		return req.res, req.winErrs, req.batchErr
	case <-req.promote:
		return e.executeBatchLeader(req)
	case <-ctx.Done():
		e.batch.mu.Lock()
		if !req.claimed {
			req.claimed = true
			e.batch.removeLocked(req)
			e.batch.mu.Unlock()
			return nil, nil, ctx.Err()
		}
		wasPromoted := req.promoted
		e.batch.mu.Unlock()
		if wasPromoted {
			e.batch.handoffOrStop()
		}
		return nil, nil, ctx.Err()
	}
}

func (e *Engine) executeBatchLeader(leader *batchRequest) ([]Evidence, []error, error) {
	defer e.batch.handoffOrStop()
	if err := leader.ctx.Err(); err != nil {
		return nil, nil, err
	}

	// Sweep waiting callers in FIFO order up to maxBatchTokens so the 122 MB
	// model weights stream once across all packed requests.
	batch := []*batchRequest{leader}
	totalTokens := leader.tokens
	totalWindows := len(leader.windows)

	e.batch.mu.Lock()
	for len(e.batch.queue) > 0 {
		next := e.batch.queue[0]
		if err := next.ctx.Err(); err != nil {
			copy(e.batch.queue, e.batch.queue[1:])
			e.batch.queue[len(e.batch.queue)-1] = nil
			e.batch.queue = e.batch.queue[:len(e.batch.queue)-1]
			next.claimed = true
			next.batchErr = err
			close(next.done)
			continue
		}
		if totalTokens+next.tokens > maxBatchTokens {
			break
		}
		copy(e.batch.queue, e.batch.queue[1:])
		e.batch.queue[len(e.batch.queue)-1] = nil
		e.batch.queue = e.batch.queue[:len(e.batch.queue)-1]
		next.claimed = true
		batch = append(batch, next)
		totalTokens += next.tokens
		totalWindows += len(next.windows)
	}
	e.batch.mu.Unlock()

	var combined []detect.EncodedWindow
	if len(batch) == 1 {
		combined = leader.windows
	} else {
		combined = make([]detect.EncodedWindow, 0, totalWindows)
		for _, br := range batch {
			combined = append(combined, br.windows...)
		}
	}

	// Only cancel the shared forward pass when every participating caller has
	// canceled (or Engine.Close cancels all scopes), so one caller canceling
	// never aborts unrelated sibling callers packed in the same batch. Note
	// that a single-caller batch uses leader.ctx directly for immediate
	// cancellation, while in a multi-caller batch the leader holds e.active > 0
	// until WindowBatch and scratch cleanup finish so Engine.Close stays race-free
	// even if a canceled follower returns early.
	batchCtx := leader.ctx
	if len(batch) > 1 {
		var cancelBatch context.CancelFunc
		batchCtx, cancelBatch = context.WithCancel(context.Background())
		defer cancelBatch()
		var alive atomic.Int32
		alive.Store(int32(len(batch)))
		stops := make([]func() bool, len(batch))
		for i, br := range batch {
			stops[i] = context.AfterFunc(br.ctx, func() {
				if alive.Add(-1) == 0 {
					cancelBatch()
				}
			})
		}
		defer func() {
			for _, stop := range stops {
				stop()
			}
		}()
	}

	e.inferences.Add(uint64(len(combined)))
	evs, winErrs, err := e.execBatch(batchCtx, combined)

	off := 0
	for i, br := range batch {
		n := len(br.windows)
		var res []Evidence
		var errs []error
		var bErr error
		if err != nil {
			if br.ctx.Err() != nil {
				bErr = br.ctx.Err()
			} else {
				bErr = err
			}
		} else if br.ctx.Err() != nil {
			bErr = br.ctx.Err()
		} else {
			res = evs[off : off+n]
			errs = winErrs[off : off+n]
		}
		off += n
		if i == 0 {
			leader.res, leader.winErrs, leader.batchErr = res, errs, bErr
		} else {
			br.res, br.winErrs, br.batchErr = res, errs, bErr
			close(br.done)
		}
	}
	return leader.res, leader.winErrs, leader.batchErr
}
