package lacuna_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"runtime/debug"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/nmeilick/go-lacuna"
	"github.com/nmeilick/go-lacuna/internal/matrix"
)

func loadEngine(t testing.TB, limits lacuna.Limits) *lacuna.Engine {
	t.Helper()
	dir := os.Getenv("LACUNA_MODEL_DIR")
	if dir == "" {
		t.Skip("set LACUNA_MODEL_DIR to the pinned v10 directory")
	}
	e, err := lacuna.Open(t.Context(), lacuna.Bundle{Dir: dir}, limits)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := e.Close(context.Background()); err != nil {
			t.Error(err)
		}
	})
	return e
}

func TestModelScope(t *testing.T) {
	e := loadEngine(t, lacuna.Limits{})
	s, err := e.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	in := []lacuna.Unit{{Text: "The password for the backup server is SilverTulip!734."}, {Text: "Summarize the report."}}
	start := make(chan struct{})
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			<-start
			got, err := s.Analyze(t.Context(), in)
			if err != nil || len(got) != 2 || len(got[0].Spans) == 0 || got[1].Unlocated || len(got[1].Spans) != 0 {
				t.Errorf("detection %#v, %v", got, err)
				return
			}
			got[0].Spans[0].Label = "changed"
		})
	}
	close(start)
	wg.Wait()
	if t.Failed() {
		return
	}
	first, err := s.Analyze(t.Context(), in)
	if err != nil || first[0].Spans[0].Label == "changed" || e.Stats().Inferences != 2 {
		t.Fatalf("shared evidence or repeated work: %v, %+v", err, e.Stats())
	}
	other, err := e.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	second, err := other.Analyze(t.Context(), in)
	if err != nil || !reflect.DeepEqual(first, second) || e.Stats().Inferences != 4 {
		t.Fatalf("scope isolation: %v %+v", err, e.Stats())
	}
	handle := *other
	handle.Close()
	long := strings.Repeat("This sentence belongs to the project notes.\n", 120)
	for i, tail := range []string{"status green", "status light"} {
		units := []lacuna.Unit{in[0], {Text: long + tail}}
		before := e.Stats()
		got, err := s.Analyze(t.Context(), units)
		if err != nil {
			t.Fatal(err)
		}
		after := e.Stats()
		if i == 1 {
			if after.UnitHits == before.UnitHits || after.WindowHits == before.WindowHits || after.Inferences-before.Inferences != 1 {
				t.Fatalf("edit rescanned history: %+v %+v", before, after)
			}
			cold, err := e.NewScope()
			if err != nil {
				t.Fatal(err)
			}
			check, err := cold.Analyze(t.Context(), units)
			cold.Close()
			if err != nil || !reflect.DeepEqual(got, check) {
				t.Fatalf("edited windows differ from cold analysis: %v", err)
			}
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if got, err := s.Analyze(ctx, in); got != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled: %v", err)
	}
	if got, err := s.Analyze(t.Context(), []lacuna.Unit{in[0], {Text: "\xff"}}); got != nil || !errors.Is(err, lacuna.ErrInvalid) {
		t.Fatalf("invalid: %v", err)
	}
	s.Close()
	if _, err := s.Analyze(t.Context(), in); !errors.Is(err, lacuna.ErrClosed) || e.Stats().CacheBytes != 0 {
		t.Fatalf("closed: %v %+v", err, e.Stats())
	}
}

func TestDynamicBatchingLiveConcurrentScopes(t *testing.T) {
	e := loadEngine(t, lacuna.Limits{})
	const callers = 16
	scopes := make([]*lacuna.Scope, callers)
	for i := range callers {
		scope, err := e.NewScope()
		if err != nil {
			t.Fatal(err)
		}
		scopes[i] = scope
		defer scope.Close()
	}

	start := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(callers)
	for i := range callers {
		go func(idx int) {
			defer wg.Done()
			<-start
			var text string
			wantSecret := idx%2 == 0
			if wantSecret {
				text = fmt.Sprintf("Ticket %d: the staging database password is SilverTulip!%03d.", idx, 700+idx)
			} else {
				text = fmt.Sprintf("Ticket %d: the nightly backup finished cleanly with zero warnings.", idx)
			}
			res, err := scopes[idx].Analyze(t.Context(), []lacuna.Unit{{Text: text}})
			if err != nil {
				t.Errorf("caller %d error: %v", idx, err)
				return
			}
			if wantSecret && len(res[0].Spans) == 0 {
				t.Errorf("caller %d missed secret in %q", idx, text)
			}
			if !wantSecret && (len(res[0].Spans) != 0 || res[0].Unlocated) {
				t.Errorf("caller %d false positive: %#v", idx, res[0])
			}
		}(i)
	}
	close(start)
	wg.Wait()
}

func TestCertWithPasswordParity(t *testing.T) {
	goroot := runtime.GOROOT()
	if goroot == "" {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		out, err := exec.CommandContext(ctx, "go", "env", "GOROOT").Output()
		if err != nil {
			t.Fatal(err)
		}
		goroot = strings.TrimSpace(string(out))
	}
	certPath := filepath.Join(goroot, "src", "crypto", "tls", "testdata", "example-cert.pem")
	certPEM, err := os.ReadFile(certPath)
	if err != nil {
		t.Fatal(err)
	}
	text := strings.TrimSpace(string(certPEM)) + "\nPassword for account test-user: banana"

	orig := matrix.ActiveTier()
	defer matrix.SetTier(orig)

	raceBuild := false
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, s := range bi.Settings {
			if s.Key == "-race" && s.Value == "true" {
				raceBuild = true
				break
			}
		}
	}

	tiers := matrix.SupportedTiers()
	for _, tier := range tiers {
		if raceBuild && tier == matrix.TierScalar && len(tiers) > 1 {
			continue
		}
		workerCounts := []int{1, 2, 0}
		if tier == matrix.TierScalar {
			workerCounts = []int{0}
		}
		for _, workers := range workerCounts {
			name := fmt.Sprintf("%s/workers=%d", tier, workers)
			t.Run(name, func(t *testing.T) {
				matrix.SetTier(tier)
				limits := lacuna.Limits{Workers: workers}
				if raceBuild && tier == matrix.TierScalar {
					limits.Timeout = 3 * time.Minute
				}
				e := loadEngine(t, limits)
				s, err := e.NewScope()
				if err != nil {
					t.Fatal(err)
				}
				defer s.Close()
				out, err := s.Protect(t.Context(), []lacuna.Unit{{Text: text}}, lacuna.Rules{})
				if err != nil {
					t.Fatal(err)
				}
				defer out.Close()
				got := out.Texts()[0]
				if strings.Contains(got, "banana") || !strings.Contains(got, lacuna.Marker) {
					t.Fatalf("expected banana to be redacted, got tail %q", got[max(0, len(got)-80):])
				}
			})
		}
	}
}

func BenchmarkScan(b *testing.B) {
	e := loadEngine(b, lacuna.Limits{})
	for _, n := range []int{1, 17, 128} {
		b.Run(fmt.Sprintf("history%d", n), func(b *testing.B) {
			s, err := e.NewScope()
			if err != nil {
				b.Fatal(err)
			}
			defer s.Close()
			in := make([]lacuna.Unit, n)
			for i := range in {
				in[i].Text = fmt.Sprintf("Please check the progress on project ticket %05d.", i)
			}
			if _, err := s.Analyze(b.Context(), in); err != nil {
				b.Fatal(err)
			}
			for _, change := range []bool{false, true} {
				b.Run(fmt.Sprintf("edit%t", change), func(b *testing.B) {
					before := e.Stats()
					b.ReportAllocs()
					for b.Loop() {
						if change {
							in[n-1].Text = fmt.Sprintf("The password for server %05d is SilverTulip!734.", e.Stats().Inferences)
						}
						if _, err := s.Analyze(b.Context(), in); err != nil {
							b.Fatal(err)
						}
					}
					b.ReportMetric(float64(e.Stats().Inferences-before.Inferences)/float64(b.N), "windows/op")
				})
			}
		})
	}
}
