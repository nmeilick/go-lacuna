package lacuna

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/nmeilick/go-lacuna/internal/detect"
)

func newFakeBatcherEngine(fn func(context.Context, []detect.EncodedWindow) ([]Evidence, []error, error)) *Engine {
	return &Engine{execBatch: fn}
}

func waitQueued(t *testing.T, e *Engine, want int) {
	t.Helper()
	synctest.Wait()
	if got := len(e.batch.queue); got != want {
		t.Errorf("queued %d callers, want %d", got, want)
	}
}

func TestDynamicBatchingCoalesce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		firstEntered := make(chan struct{})
		releaseFirst := make(chan struct{})
		var batchCalls atomic.Int32
		var maxBatch atomic.Int32

		e := newFakeBatcherEngine(func(ctx context.Context, wins []detect.EncodedWindow) ([]Evidence, []error, error) {
			call := batchCalls.Add(1)
			n := int32(len(wins))
			for {
				cur := maxBatch.Load()
				if n <= cur || maxBatch.CompareAndSwap(cur, n) {
					break
				}
			}
			if call == 1 {
				close(firstEntered)
				<-releaseFirst
			}
			evs := make([]Evidence, len(wins))
			errs := make([]error, len(wins))
			for i, w := range wins {
				evs[i] = Evidence{Spans: []Span{{Start: 0, End: len(w.Text), Label: w.Text, Confidence: 1}}}
			}
			return evs, errs, nil
		})

		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			evs, errs, err := e.runBatchedWindows(t.Context(), []detect.EncodedWindow{{Text: "leader"}})
			if err != nil || errs[0] != nil || len(evs) != 1 || evs[0].Spans[0].Label != "leader" {
				t.Errorf("leader got evs=%#v errs=%v err=%v", evs, errs, err)
			}
		}()
		<-firstEntered

		const followers = 8
		for i := range followers {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				tag := fmt.Sprintf("follower-%d", idx)
				evs, errs, err := e.runBatchedWindows(t.Context(), []detect.EncodedWindow{{Text: tag}})
				if err != nil || errs[0] != nil || len(evs) != 1 || evs[0].Spans[0].Label != tag {
					t.Errorf("follower %d got evs=%#v errs=%v err=%v", idx, evs, errs, err)
				}
			}(i)
		}

		waitQueued(t, e, followers)

		close(releaseFirst)
		wg.Wait()

		if got := batchCalls.Load(); got != 2 {
			t.Fatalf("expected 2 batch calls (1 leader + 1 combined batch of 8), got %d", got)
		}
		if got := maxBatch.Load(); got != followers {
			t.Fatalf("expected combined batch of %d windows, got %d", followers, got)
		}
	})
}

func TestDynamicBatchingIsolation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		batch1Entered := make(chan struct{})
		releaseBatch1 := make(chan struct{})
		batch2Entered := make(chan struct{})
		releaseBatch2 := make(chan struct{})
		var calls atomic.Int32
		var batch2CtxCanceled atomic.Bool

		e := newFakeBatcherEngine(func(ctx context.Context, wins []detect.EncodedWindow) ([]Evidence, []error, error) {
			switch calls.Add(1) {
			case 1:
				close(batch1Entered)
				<-releaseBatch1
				return make([]Evidence, len(wins)), make([]error, len(wins)), nil
			case 2:
				close(batch2Entered)
				<-releaseBatch2
				if ctx.Err() != nil {
					batch2CtxCanceled.Store(true)
					return nil, nil, ctx.Err()
				}
				evs := make([]Evidence, len(wins))
				errs := make([]error, len(wins))
				for i, w := range wins {
					if w.Text == "bad" {
						errs[i] = ErrInference
						continue
					}
					evs[i] = Evidence{Spans: []Span{{Start: 0, End: len(w.Text), Label: w.Text, Confidence: 1}}}
				}
				return evs, errs, nil
			default:
				return make([]Evidence, len(wins)), make([]error, len(wins)), nil
			}
		})

		holdDone := make(chan error, 1)
		go func() {
			_, _, err := e.runBatchedWindows(t.Context(), []detect.EncodedWindow{{Text: "hold"}})
			holdDone <- err
		}()
		<-batch1Entered

		cancelCtx, cancelFn := context.WithCancel(t.Context())
		defer cancelFn()

		errCancel := make(chan error, 1)
		errBad := make(chan error, 1)
		errGood := make(chan error, 1)

		go func() {
			_, _, err := e.runBatchedWindows(cancelCtx, []detect.EncodedWindow{{Text: "will-cancel"}})
			errCancel <- err
		}()
		waitQueued(t, e, 1)
		go func() {
			_, errs, err := e.runBatchedWindows(t.Context(), []detect.EncodedWindow{{Text: "bad"}})
			if err != nil {
				errBad <- err
				return
			}
			errBad <- errs[0]
		}()
		go func() {
			evs, errs, err := e.runBatchedWindows(t.Context(), []detect.EncodedWindow{{Text: "good"}})
			if err == nil && errs[0] != nil {
				err = errs[0]
			}
			if err == nil && (len(evs) != 1 || evs[0].Spans[0].Label != "good") {
				err = fmt.Errorf("unexpected good result: %#v", evs)
			}
			errGood <- err
		}()

		waitQueued(t, e, 3)

		close(releaseBatch1)
		if err := <-holdDone; err != nil {
			t.Fatalf("hold failed: %v", err)
		}
		<-batch2Entered

		// Cancel one caller while the combined batch is executing; sibling must finish cleanly.
		cancelFn()
		synctest.Wait()
		close(releaseBatch2)

		if err := <-errCancel; !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled caller got %v, want context.Canceled", err)
		}
		if err := <-errBad; !errors.Is(err, ErrInference) {
			t.Fatalf("bad window caller got %v, want ErrInference", err)
		}
		if err := <-errGood; err != nil {
			t.Fatalf("good sibling caller failed: %v", err)
		}
		if batch2CtxCanceled.Load() {
			t.Fatal("canceling one caller canceled shared batchCtx while siblings were still live")
		}
	})
}

func TestDynamicBatchingPromotedCancelHandoff(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		firstEntered := make(chan struct{})
		releaseFirst := make(chan struct{})
		var calls atomic.Int32

		e := newFakeBatcherEngine(func(ctx context.Context, wins []detect.EncodedWindow) ([]Evidence, []error, error) {
			if calls.Add(1) == 1 {
				close(firstEntered)
				<-releaseFirst
			}
			evs := make([]Evidence, len(wins))
			for i, w := range wins {
				evs[i] = Evidence{Spans: []Span{{Start: 0, End: len(w.Text), Label: w.Text, Confidence: 1}}}
			}
			return evs, make([]error, len(wins)), nil
		})

		holdDone := make(chan error, 1)
		go func() {
			_, _, err := e.runBatchedWindows(t.Context(), []detect.EncodedWindow{{Text: "first"}})
			holdDone <- err
		}()
		<-firstEntered

		// Queue waiter1 (canceled right before handoff) and waiter2 (live).
		ctx1, cancel1 := context.WithCancel(t.Context())
		done1 := make(chan error, 1)
		done2 := make(chan error, 1)
		go func() {
			_, _, err := e.runBatchedWindows(ctx1, []detect.EncodedWindow{{Text: "waiter1"}})
			done1 <- err
		}()
		waitQueued(t, e, 1)
		go func() {
			evs, errs, err := e.runBatchedWindows(t.Context(), []detect.EncodedWindow{{Text: "waiter2"}})
			if err == nil && errs[0] != nil {
				err = errs[0]
			}
			if err == nil && evs[0].Spans[0].Label != "waiter2" {
				err = fmt.Errorf("bad label %#v", evs)
			}
			done2 <- err
		}()

		waitQueued(t, e, 2)

		cancel1()
		close(releaseFirst)
		if err := <-holdDone; err != nil {
			t.Fatalf("first failed: %v", err)
		}
		if err := <-done1; !errors.Is(err, context.Canceled) {
			t.Fatalf("waiter1 got %v, want context.Canceled", err)
		}
		if err := <-done2; err != nil {
			t.Fatalf("waiter2 failed after waiter1 canceled: %v", err)
		}

		// Deterministically exercise the promoted-and-canceled handoff branch:
		// pre-promote a request with a canceled context while waiter3 sits queued,
		// and verify executeBatchLeader hands leadership to waiter3 cleanly.
		e.batch.mu.Lock()
		e.batch.running = true
		w3Done := make(chan error, 1)
		go func() {
			evs, errs, err := e.runBatchedWindows(t.Context(), []detect.EncodedWindow{{Text: "waiter3"}})
			if err == nil && errs[0] != nil {
				err = errs[0]
			}
			if err == nil && evs[0].Spans[0].Label != "waiter3" {
				err = fmt.Errorf("bad label %#v", evs)
			}
			w3Done <- err
		}()
		e.batch.mu.Unlock()

		waitQueued(t, e, 1)

		canceledCtx, cfn := context.WithCancel(t.Context())
		cfn()
		promotedCanceled := &batchRequest{
			ctx:      canceledCtx,
			windows:  []detect.EncodedWindow{{Text: "promoted-canceled"}},
			done:     make(chan struct{}),
			promote:  make(chan struct{}, 1),
			claimed:  true,
			promoted: true,
		}
		if _, _, err := e.executeBatchLeader(promotedCanceled); !errors.Is(err, context.Canceled) {
			t.Fatalf("promoted canceled leader got %v, want context.Canceled", err)
		}
		if err := <-w3Done; err != nil {
			t.Fatalf("waiter3 stalled or failed after promoted leader canceled: %v", err)
		}
	})
}
