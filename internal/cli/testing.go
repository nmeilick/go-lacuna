package cli

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/spf13/cobra"

	lacuna "github.com/nmeilick/go-lacuna"
	"github.com/nmeilick/go-lacuna/internal/matrix"
)

func (a *App) testCommand() *cobra.Command {
	cmd := a.command(&cobra.Command{
		Use:   "test",
		Short: "Run reference accuracy suites and warm latency benchmarks",
	})
	cmd.AddCommand(
		a.testSuiteCommand(),
		a.testBenchCommand(),
	)
	return cmd
}

func (a *App) selectTiers(allTiers, includeScalar bool) []matrix.Tier {
	if !allTiers {
		return []matrix.Tier{matrix.ActiveTier()}
	}
	var out []matrix.Tier
	for _, t := range matrix.SupportedTiers() {
		if t == matrix.TierScalar && !includeScalar && len(matrix.SupportedTiers()) > 1 {
			continue
		}
		out = append(out, t)
	}
	return out
}

func (a *App) testSuiteCommand() *cobra.Command {
	var allTiers bool
	var includeScalar bool

	cmd := a.command(&cobra.Command{
		Use:   "suite <reference.jsonl>",
		Short: "Evaluate a JSONL reference dataset against the local engine",
		Long:  "Compare engine output against reference JSONL rows containing text, action (allow or redact), and ranges with label and Unicode character offsets.\nUse --all-tiers to verify numerical parity across every SIMD tier supported by this CPU.",
		Args:  exactArgs(1, "reference.jsonl"),
		Example: strings.Join([]string{
			"  " + a.name + " test suite ./reference.jsonl",
			"  " + a.name + " test suite --all-tiers ./reference.jsonl",
			"  " + a.name + " -j test suite ./reference.jsonl",
		}, "\n"),
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			type refRange struct {
				Label      string `json:"label"`
				Start, End int
			}
			type refCase struct {
				line     int
				text     string
				wantWarn bool
				expected map[refRange]bool
			}

			f, err := os.Open(args[0])
			if err != nil {
				return newRunError(fmt.Sprintf("cannot open reference file %s", args[0]), "", err)
			}
			defer f.Close()

			var cases []refCase
			sc := bufio.NewScanner(f)
			sc.Buffer(make([]byte, 64<<10), 4<<20)
			line := 0
			for sc.Scan() {
				line++
				raw := strings.TrimSpace(sc.Text())
				if raw == "" {
					continue
				}
				var sample struct {
					Text   string     `json:"text"`
					Action string     `json:"action"`
					Ranges []refRange `json:"ranges"`
				}
				if err := json.Unmarshal([]byte(raw), &sample); err != nil {
					return newRunError(fmt.Sprintf("invalid JSON on line %d of %s", line, args[0]), "", err)
				}
				if (sample.Action != "allow" && sample.Action != "redact") || (sample.Action == "allow" && len(sample.Ranges) != 0) {
					return newUsageError(fmt.Sprintf("invalid reference decision on line %d", line), "action must be allow (with empty ranges) or redact")
				}
				offsets := make([]int, 0, len(sample.Text)+1)
				for off := range sample.Text {
					offsets = append(offsets, off)
				}
				offsets = append(offsets, len(sample.Text))
				exp := make(map[refRange]bool, len(sample.Ranges))
				for _, r := range sample.Ranges {
					if r.Start < 0 || r.Start >= r.End || r.End >= len(offsets) {
						return newUsageError(fmt.Sprintf("invalid character interval on line %d", line), "")
					}
					exp[refRange{Label: r.Label, Start: offsets[r.Start], End: offsets[r.End]}] = true
				}
				cases = append(cases, refCase{
					line:     line,
					text:     sample.Text,
					wantWarn: sample.Action == "redact" && len(sample.Ranges) == 0,
					expected: exp,
				})
			}
			if err := sc.Err(); err != nil {
				return newRunError("failed to read reference file", "", err)
			}
			if len(cases) == 0 {
				return newUsageError("reference file contains no test cases", "")
			}

			type tierMismatch struct {
				Case int    `json:"case"`
				Got  string `json:"got"`
				Want string `json:"want"`
			}
			type tierReport struct {
				Tier       string         `json:"tier"`
				Total      int            `json:"total"`
				Passed     int            `json:"passed"`
				Failed     int            `json:"failed"`
				Inferences uint64         `json:"inferences"`
				DurationMS float64        `json:"duration_ms"`
				Mismatches []tierMismatch `json:"mismatches,omitempty"`
			}

			tiers := a.selectTiers(allTiers, includeScalar)
			reports := make([]tierReport, 0, len(tiers))
			anyFailed := false

			for _, tier := range tiers {
				matrix.SetTier(tier)
				e, err := a.openEngine(cmd.Context())
				if err != nil {
					return err
				}
				scope, err := e.NewScope()
				if err != nil {
					e.Close(context.Background())
					return newRunError("failed to open scope", "", err)
				}
				t0 := time.Now()
				var mismatches []tierMismatch
				for _, c := range cases {
					evs, err := scope.Analyze(cmd.Context(), []lacuna.Unit{{Text: c.text}})
					if err != nil {
						scope.Close()
						e.Close(context.Background())
						return newRunError(fmt.Sprintf("inference failed on case %d (%s)", c.line, tier), "", err)
					}
					got := evs[0]
					actual := make(map[refRange]bool, len(got.Spans))
					for _, sp := range got.Spans {
						actual[refRange{Label: sp.Label, Start: sp.Start, End: sp.End}] = true
					}
					if got.Unlocated != c.wantWarn || !maps.Equal(actual, c.expected) {
						mismatches = append(mismatches, tierMismatch{
							Case: c.line,
							Got:  fmt.Sprintf("spans=%d unlocated=%t", len(actual), got.Unlocated),
							Want: fmt.Sprintf("spans=%d unlocated=%t", len(c.expected), c.wantWarn),
						})
					}
				}
				elapsed := time.Since(t0)
				infs := e.Stats().Inferences
				scope.Close()
				e.Close(context.Background())

				if len(mismatches) > 0 {
					anyFailed = true
				}
				reports = append(reports, tierReport{
					Tier:       tier.String(),
					Total:      len(cases),
					Passed:     len(cases) - len(mismatches),
					Failed:     len(mismatches),
					Inferences: infs,
					DurationMS: float64(elapsed) / 1e6,
					Mismatches: mismatches,
				})
			}

			if a.globals.json {
				if err := writeJSON(a.stdout, map[string]any{
					"suite":  args[0],
					"cases":  len(cases),
					"passed": !anyFailed,
					"tiers":  reports,
				}); err != nil {
					return err
				}
			} else {
				tw := newTable(a.stdout)
				fmt.Fprintln(tw, "TIER\tPASSED\tFAILED\tINFERENCES\tTIME")
				for _, r := range reports {
					fmt.Fprintf(tw, "%s\t%d/%d\t%d\t%d\t%.0fms\n", r.Tier, r.Passed, r.Total, r.Failed, r.Inferences, r.DurationMS)
				}
				if err := tw.Flush(); err != nil {
					return err
				}
				for _, r := range reports {
					for _, m := range r.Mismatches {
						fmt.Fprintf(a.stderr, "mismatch [%s] case %d: got %s, want %s\n", r.Tier, m.Case, m.Got, m.Want)
					}
				}
			}
			if anyFailed {
				return newExitError(exitFinding)
			}
			return nil
		},
	})
	cmd.Flags().BoolVar(&allTiers, "all-tiers", false, "Run the suite across every SIMD tier supported by this CPU")
	cmd.Flags().BoolVar(&includeScalar, "include-scalar", false, "Include the portable Go scalar tier with --all-tiers")
	return cmd
}

func (a *App) testBenchCommand() *cobra.Command {
	var allTiers bool
	var includeScalar bool
	var iterations int
	var warmup int
	var concurrent int
	var inputFile string

	cmd := a.command(&cobra.Command{
		Use:   "bench",
		Short: "Run warm latency and concurrent throughput benchmarks",
		Long:  "Measure warm inference latencies across standard synthetic workloads (short prose, 128/256/512 tokens, 4.8 KB log) or a custom --input file, plus concurrent dynamic batching throughput.",
		Args:  noArgs,
		Example: strings.Join([]string{
			"  " + a.name + " test bench",
			"  " + a.name + " -w 1 test bench --iterations 11",
			"  " + a.name + " test bench --all-tiers --concurrent 32",
		}, "\n"),
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			if iterations < 1 {
				return newUsageError("--iterations must be positive", "")
			}
			if warmup < 0 {
				return newUsageError("--warmup must be non-negative", "")
			}
			if concurrent < 0 || concurrent > 256 {
				return newUsageError("invalid --concurrent value", "valid range: 0..256")
			}

			type benchWorkload struct {
				name string
				text string
			}
			var workloads []benchWorkload
			if inputFile != "" {
				data, err := os.ReadFile(inputFile)
				if err != nil {
					return newRunError(fmt.Sprintf("cannot read benchmark input %s", inputFile), "", err)
				}
				workloads = []benchWorkload{{name: inputFile, text: string(data)}}
			} else {
				workloads = []benchWorkload{
					{name: "short", text: "The password for the backup server is SilverTulip!734."},
					{name: "128t", text: strings.Repeat("Review the weekly architecture notes and update the status dashboard. ", 10)},
					{name: "256t", text: strings.Repeat("Review the weekly architecture notes and update the status dashboard. ", 21)},
					{name: "512t", text: strings.Repeat("Review the weekly architecture notes and update the status dashboard. ", 42)},
					{name: "log4k", text: strings.Repeat("2026-04-12T10:21:03Z INFO worker=3 job=sync-418 status=ok duration=14ms\n", 68)},
				}
			}

			type benchRow struct {
				Tier     string  `json:"tier"`
				Workload string  `json:"workload"`
				MinMS    float64 `json:"min_ms"`
				MedianMS float64 `json:"median_ms"`
				P95MS    float64 `json:"p95_ms"`
				ReqPerS  float64 `json:"req_per_sec,omitempty"`
			}

			tiers := a.selectTiers(allTiers, includeScalar)
			var rows []benchRow
			ctx := cmd.Context()

			for _, tier := range tiers {
				matrix.SetTier(tier)
				e, err := a.openEngineWithConcurrency(ctx, concurrent)
				if err != nil {
					return err
				}
				for _, wl := range workloads {
					for range warmup {
						s, err := e.NewScope()
						if err != nil {
							e.Close(context.Background())
							return newRunError("scope error", "", err)
						}
						if _, err := s.Analyze(ctx, []lacuna.Unit{{Text: wl.text}}); err != nil {
							s.Close()
							e.Close(context.Background())
							return newRunError("benchmark warmup failed", "", err)
						}
						s.Close()
					}
					ds := make([]time.Duration, iterations)
					for i := range iterations {
						s, err := e.NewScope()
						if err != nil {
							e.Close(context.Background())
							return newRunError("scope error", "", err)
						}
						t0 := time.Now()
						_, err = s.Analyze(ctx, []lacuna.Unit{{Text: wl.text}})
						ds[i] = time.Since(t0)
						s.Close()
						if err != nil {
							e.Close(context.Background())
							return newRunError("benchmark run failed", "", err)
						}
					}
					minD, medD, p95D := summarizeDurations(ds)
					rows = append(rows, benchRow{
						Tier:     tier.String(),
						Workload: wl.name,
						MinMS:    float64(minD) / 1e6,
						MedianMS: float64(medD) / 1e6,
						P95MS:    float64(p95D) / 1e6,
					})
				}

				if concurrent > 0 {
					shortText := workloads[0].text
					runBatch := func() (time.Duration, error) {
						var wg sync.WaitGroup
						start := make(chan struct{})
						errCh := make(chan error, concurrent)
						for range concurrent {
							wg.Add(1)
							go func() {
								defer wg.Done()
								s, err := e.NewScope()
								if err != nil {
									errCh <- err
									return
								}
								defer s.Close()
								<-start
								if _, err := s.Analyze(ctx, []lacuna.Unit{{Text: shortText}}); err != nil {
									errCh <- err
								}
							}()
						}
						t0 := time.Now()
						close(start)
						wg.Wait()
						close(errCh)
						for err := range errCh {
							return 0, err
						}
						return time.Since(t0), nil
					}
					if warmup > 0 {
						if _, err := runBatch(); err != nil {
							e.Close(context.Background())
							return newRunError("concurrent warmup failed", "", err)
						}
					}
					ds := make([]time.Duration, iterations)
					for i := range iterations {
						d, err := runBatch()
						if err != nil {
							e.Close(context.Background())
							return newRunError("concurrent benchmark failed", "", err)
						}
						ds[i] = d
					}
					minD, medD, p95D := summarizeDurations(ds)
					rows = append(rows, benchRow{
						Tier:     tier.String(),
						Workload: fmt.Sprintf("concurrent-%d", concurrent),
						MinMS:    float64(minD) / 1e6,
						MedianMS: float64(medD) / 1e6,
						P95MS:    float64(p95D) / 1e6,
						ReqPerS:  float64(concurrent) / medD.Seconds(),
					})
				}
				e.Close(context.Background())
			}

			workers := a.effective.Workers
			if workers == 0 {
				workers = matrix.DefaultWorkers()
			}
			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{
					"workers":    workers,
					"iterations": iterations,
					"results":    rows,
				})
			}
			tw := newTable(a.stdout)
			fmt.Fprintln(tw, "TIER\tWORKLOAD\tMIN\tMEDIAN\tP95\tTHROUGHPUT")
			for _, r := range rows {
				tp := "-"
				if r.ReqPerS > 0 {
					tp = fmt.Sprintf("%.0f req/s", r.ReqPerS)
				}
				fmt.Fprintf(tw, "%s\t%s\t%.2fms\t%.2fms\t%.2fms\t%s\n", r.Tier, r.Workload, r.MinMS, r.MedianMS, r.P95MS, tp)
			}
			return tw.Flush()
		},
	})
	f := cmd.Flags()
	f.BoolVar(&allTiers, "all-tiers", false, "Benchmark every SIMD tier supported by this CPU")
	f.BoolVar(&includeScalar, "include-scalar", false, "Include the portable Go scalar tier with --all-tiers")
	f.IntVar(&iterations, "iterations", 7, "Measured iterations per workload")
	f.IntVar(&warmup, "warmup", 2, "Warmup runs per workload before timing")
	f.IntVar(&concurrent, "concurrent", 32, "Concurrent callers for dynamic batching benchmark (0 to disable)")
	f.StringVar(&inputFile, "input", "", "Optional single file path to benchmark instead of built-in workloads")
	return cmd
}

func summarizeDurations(ds []time.Duration) (minD, medD, p95D time.Duration) {
	cp := slices.Clone(ds)
	slices.Sort(cp)
	minD = cp[0]
	medD = cp[len(cp)/2]
	idx := (len(cp)*95+99)/100 - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	p95D = cp[idx]
	return minD, medD, p95D
}
