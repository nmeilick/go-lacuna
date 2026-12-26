package matrix

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
)

// Pool executes independent work tiles across persistent worker goroutines
// using dynamic atomic work-stealing. Fast cores (e.g. Intel P-cores) pull
// proportionally more tiles than slower cores (E-cores or loaded cores) with
// minimal barrier skew. When no session is active, workers sleep on a condition
// variable and consume zero CPU.
type Pool struct {
	n int // total workers including the calling goroutine (worker 0)

	// Session and backoff parking state (protected by mu/cond when parked).
	mu     sync.Mutex
	cond   *sync.Cond
	active atomic.Bool
	closed atomic.Bool
	parked atomic.Int32
	doneCh chan struct{}
	wg     sync.WaitGroup

	// Active dispatch state. Each Parallel call publishes an immutable poolRound
	// pointer; workers dynamically steal tasks until r.next >= r.nTasks and
	// Parallel returns as soon as r.done == r.nTasks, so preempted or waking
	// workers never stall the barrier.
	_   [64]byte
	cur atomic.Pointer[poolRound]

	nextID       uint64
	sessionDepth int
}

type poolRound struct {
	id      uint64
	fn      func(worker, task int)
	nTasks  int64
	waiting atomic.Bool
	_       [39]byte
	next    atomic.Int64
	_       [56]byte
	done    atomic.Int64
}

// DefaultWorkers returns a default parallelism sized to physical CPU cores
// (avoiding SMT L1d/SIMD contention) and aligned with Lacuna's 12-head /
// 12-tile transformer geometry, bounded by GOMAXPROCS and 24.
func DefaultWorkers() int {
	maxProcs := runtime.GOMAXPROCS(0)
	if maxProcs <= 1 {
		return 1
	}
	phys := physicalCores()
	if phys <= 0 || phys > maxProcs {
		phys = maxProcs
	}
	if phys > 12 && phys < 24 {
		return 12
	}
	return min(phys, 24)
}

func physicalCores() int {
	entries, err := filepath.Glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list")
	if err != nil || len(entries) == 0 {
		return 0
	}
	seen := make(map[string]struct{}, len(entries))
	for _, p := range entries {
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		key := strings.TrimSpace(string(b))
		if key != "" {
			seen[key] = struct{}{}
		}
	}
	return len(seen)
}

// NewPool creates a worker pool with n total threads (including the caller).
// Passing n <= 1 returns an inline pool with no background goroutines.
func NewPool(n int) *Pool {
	if n <= 1 {
		return &Pool{n: 1}
	}
	p := &Pool{n: n, doneCh: make(chan struct{}, 1)}
	p.cond = sync.NewCond(&p.mu)
	p.wg.Add(n - 1)
	for id := 1; id < n; id++ {
		go p.workerLoop(id)
	}
	return p
}

// Workers returns the total worker count (at least 1).
func (p *Pool) Workers() int {
	if p == nil || p.n < 1 {
		return 1
	}
	return p.n
}

// Begin opens a session of back-to-back Parallel barriers (such as one forward
// pass through all 22 transformer layers). Workers stay hot briefly between
// barriers and park automatically if no work arrives or the host is contended.
// Every Begin must be paired with End.
func (p *Pool) Begin() {
	if p == nil || p.n <= 1 {
		return
	}
	p.sessionDepth++
	if p.sessionDepth > 1 {
		return
	}
	p.active.Store(true)
}

// End parks worker goroutines once the outermost active session completes.
func (p *Pool) End() {
	if p == nil || p.n <= 1 {
		return
	}
	p.sessionDepth--
	if p.sessionDepth > 0 {
		return
	}
	p.cur.Store(nil)
	p.active.Store(false)
}

// Close shuts down all worker goroutines and waits for them to exit.
func (p *Pool) Close() {
	if p == nil || p.n <= 1 {
		return
	}
	p.cur.Store(nil)
	p.mu.Lock()
	if !p.closed.Swap(true) {
		p.active.Store(false)
		p.cond.Broadcast()
	}
	p.mu.Unlock()
	p.wg.Wait()
}

// Parallel executes fn(workerID, task) for every task in [0, nTasks).
// Tasks are claimed dynamically via an atomic counter. Must not be called
// concurrently on the same Pool from multiple callers at once.
func (p *Pool) Parallel(nTasks int, fn func(worker, task int)) {
	if nTasks <= 0 {
		return
	}
	if p == nil || p.n <= 1 || nTasks == 1 {
		for t := range nTasks {
			fn(0, t)
		}
		return
	}
	autoSession := p.sessionDepth == 0
	if autoSession {
		p.Begin()
		defer p.End()
	}
	p.nextID++
	r := &poolRound{id: p.nextID, fn: fn, nTasks: int64(nTasks)}
	p.cur.Store(r)
	if parked := p.parked.Load(); parked > 0 {
		awake := (p.n - 1) - int(parked)
		want := min(nTasks-1-awake, int(parked))
		if want > 0 {
			p.mu.Lock()
			if want >= int(parked) {
				p.cond.Broadcast()
			} else {
				for range want {
					p.cond.Signal()
				}
			}
			p.mu.Unlock()
		}
	}

	// Caller participates as worker 0.
	var completed int64
	for {
		t := r.next.Add(1) - 1
		if t >= r.nTasks {
			break
		}
		fn(0, int(t))
		completed++
	}
	if completed > 0 {
		r.done.Add(completed)
	}

	// Wait for any workers still executing claimed tasks. Spin briefly for fast
	// barriers, yield a few times, then park on doneCh so preempted workers
	// get CPU time immediately under heavy host contention.
	if r.done.Load() < r.nTasks {
		for spin := 0; spin < 128 && r.done.Load() < r.nTasks; spin++ {
			cpuPause()
		}
		for y := 0; y < 4 && r.done.Load() < r.nTasks; y++ {
			runtime.Gosched()
			for spin := 0; spin < 32 && r.done.Load() < r.nTasks; spin++ {
				cpuPause()
			}
		}
		if r.done.Load() < r.nTasks {
			r.waiting.Store(true)
			for r.done.Load() < r.nTasks {
				<-p.doneCh
			}
		}
	}
	// Drop the published reference once all tasks have finished so captured
	// request buffers can be collected promptly.
	p.cur.Store(nil)
}

func (p *Pool) workerLoop(id int) {
	defer p.wg.Done()
	var lastID uint64
	for {
		r := p.cur.Load()
		if !p.active.Load() || r == nil || r.id == lastID {
			if p.active.Load() && !p.closed.Load() {
				// Phase 1: short PAUSE spin (~45-55 us) bridges back-to-back
				// layer barriers and short single-threaded norms without mutex
				// wakeups on idle CPUs, while still parking quickly under load.
				for spin := 0; spin < 512; spin++ {
					cpuPause()
					r = p.cur.Load()
					if (r != nil && r.id != lastID) || !p.active.Load() || p.closed.Load() {
						break
					}
				}
				// Phase 2: brief Gosched yields let runnable goroutines on the
				// same P progress before parking in the kernel.
				for y := 0; y < 4 && (r == nil || r.id == lastID) && p.active.Load() && !p.closed.Load(); y++ {
					runtime.Gosched()
					for spin := 0; spin < 32; spin++ {
						cpuPause()
						r = p.cur.Load()
						if (r != nil && r.id != lastID) || !p.active.Load() || p.closed.Load() {
							break
						}
					}
				}
			}
			if p.closed.Load() {
				return
			}
			// Phase 3: park at 0% CPU until new work is published or pool closes.
			// Under heavy OS contention, parking stops idle workers from
			// competing with a preempted worker that still holds a task.
			if !p.active.Load() || r == nil || r.id == lastID {
				r = nil // drop any round pointer before sleeping so GC can reclaim closures
				p.parked.Add(1)
				p.mu.Lock()
				for {
					if p.closed.Load() {
						p.mu.Unlock()
						p.parked.Add(-1)
						return
					}
					r = p.cur.Load()
					if r != nil && r.id != lastID {
						break
					}
					r = nil
					p.cond.Wait()
				}
				p.mu.Unlock()
				p.parked.Add(-1)
			}
		}
		if p.closed.Load() {
			return
		}
		lastID = r.id
		var completed int64
		for {
			t := r.next.Add(1) - 1
			if t >= r.nTasks {
				break
			}
			r.fn(id, int(t))
			completed++
		}
		if completed > 0 {
			if r.done.Add(completed) == r.nTasks && r.waiting.Load() {
				select {
				case p.doneCh <- struct{}{}:
				default:
				}
			}
		}
		r = nil
	}
}
