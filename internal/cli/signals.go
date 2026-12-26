package cli

import (
	"context"
	"os"
	"os/signal"
	"sync/atomic"
	"syscall"
)

type signalState struct {
	cancelled atomic.Bool
	stopFn    context.CancelFunc
}

func signalContext(parent context.Context) (context.Context, *signalState) {
	ctx, cancel := context.WithCancel(parent)
	ch := make(chan os.Signal, 2)
	signal.Notify(ch, os.Interrupt, syscall.SIGTERM)
	state := &signalState{}
	done := make(chan struct{})
	state.stopFn = func() {
		signal.Stop(ch)
		cancel()
		close(done)
	}
	go func() {
		select {
		case <-ch:
			state.cancelled.Store(true)
			cancel()
			// Second signal forces immediate exit during shutdown.
			select {
			case <-ch:
				os.Exit(exitInterrupted)
			case <-done:
			}
		case <-done:
		}
	}()
	return ctx, state
}

func (s *signalState) interrupted() bool {
	return s != nil && s.cancelled.Load()
}

func (s *signalState) stop() {
	if s != nil && s.stopFn != nil {
		s.stopFn()
	}
}
