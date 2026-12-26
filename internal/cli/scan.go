package cli

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/spf13/cobra"

	lacuna "github.com/nmeilick/go-lacuna"
	"github.com/nmeilick/go-lacuna/internal/matrix"
	"github.com/nmeilick/go-lacuna/labels"
)

type inputDoc struct {
	Name string
	Path string // non-empty for real files on disk
	Perm os.FileMode
	Text string
}

type policyFlags struct {
	rejectLabels []string
	allowLabels  []string
}

type maskFlags struct {
	mask      string
	maskStyle string
	maskOpen  string
	maskClose string
}

func (a *App) openEngine(ctx context.Context) (*lacuna.Engine, error) {
	return a.openEngineWithConcurrency(ctx, 0)
}

func (a *App) openEngineWithConcurrency(ctx context.Context, concurrency int) (*lacuna.Engine, error) {
	dir := a.effective.ModelDir
	if dir == "" {
		return nil, newUsageError("no model directory configured", "run '"+a.name+" model download' or pass --model <dir>")
	}
	limits := lacuna.Limits{
		Workers:    a.effective.Workers,
		CacheBytes: a.effective.CacheBytes,
		Timeout:    a.effective.Timeout,
	}
	if concurrency > 0 {
		// Non-priority callers can use up to Queue - Queue/8 slots.
		needQueue := (concurrency*8 + 6) / 7
		if needQueue > 64 {
			limits.Queue = min(needQueue, 512)
		}
		if concurrency > 256 {
			limits.Scopes = min(concurrency+16, 4096)
		}
	}
	a.diagf(1, "loading model from %s (tier=%s, workers=%d)", dir, matrix.ActiveTier(), limits.Workers)
	engine, err := lacuna.Open(ctx, lacuna.Bundle{Dir: dir}, limits)
	if err != nil {
		if errors.Is(err, lacuna.ErrBundle) {
			return nil, newRunError(
				fmt.Sprintf("cannot open verified v10 INT8 model bundle at %s", dir),
				"run '"+a.name+" model download' to fetch the pinned files or '"+a.name+" model verify' to diagnose",
				err,
			)
		}
		return nil, newRunError("failed to open engine", "", err)
	}
	return engine, nil
}

func (a *App) readInputs(args []string, inlineText string, inlineSet bool) ([]inputDoc, error) {
	if inlineSet && len(args) > 0 {
		return nil, newUsageError("cannot combine --text with positional file arguments", "pass either --text or file paths, not both")
	}
	if inlineSet {
		return []inputDoc{{Name: "(inline)", Text: inlineText}}, nil
	}
	if len(args) == 0 {
		if a.stdinIsTTY() && !a.globals.quiet {
			fmt.Fprintln(a.stderr, "reading from stdin (press Ctrl-D to finish)...")
		}
		data, err := io.ReadAll(io.LimitReader(a.stdin, lacuna.MaxInputBytes+1))
		if err != nil {
			return nil, newRunError("failed to read stdin", "", err)
		}
		if len(data) > lacuna.MaxInputBytes {
			return nil, newRunError("stdin exceeds maximum input size (16 MiB)", "", lacuna.ErrLimit)
		}
		return []inputDoc{{Name: "(stdin)", Text: string(data)}}, nil
	}
	docs := make([]inputDoc, 0, len(args))
	stdinUsed := false
	for _, arg := range args {
		if arg == "-" {
			if stdinUsed {
				return nil, newUsageError("stdin ('-') specified more than once", "")
			}
			stdinUsed = true
			data, err := io.ReadAll(io.LimitReader(a.stdin, lacuna.MaxInputBytes+1))
			if err != nil {
				return nil, newRunError("failed to read stdin", "", err)
			}
			if len(data) > lacuna.MaxInputBytes {
				return nil, newRunError("stdin exceeds maximum input size (16 MiB)", "", lacuna.ErrLimit)
			}
			docs = append(docs, inputDoc{Name: "(stdin)", Text: string(data)})
			continue
		}
		info, err := os.Stat(arg)
		if err != nil {
			return nil, newRunError(fmt.Sprintf("cannot read %s", arg), "", err)
		}
		if info.IsDir() {
			return nil, newUsageError(fmt.Sprintf("%s is a directory", arg), "pass file paths rather than directories")
		}
		if info.Size() > lacuna.MaxInputBytes {
			return nil, newRunError(fmt.Sprintf("%s exceeds maximum input size (16 MiB)", arg), "", lacuna.ErrLimit)
		}
		f, err := os.Open(arg)
		if err != nil {
			return nil, newRunError(fmt.Sprintf("cannot read %s", arg), "", err)
		}
		data, err := io.ReadAll(io.LimitReader(f, lacuna.MaxInputBytes+1))
		_ = f.Close()
		if err != nil {
			return nil, newRunError(fmt.Sprintf("cannot read %s", arg), "", err)
		}
		if len(data) > lacuna.MaxInputBytes {
			return nil, newRunError(fmt.Sprintf("%s exceeds maximum input size (16 MiB)", arg), "", lacuna.ErrLimit)
		}
		docs = append(docs, inputDoc{Name: arg, Path: arg, Perm: info.Mode().Perm(), Text: string(data)})
	}
	return docs, nil
}

func (a *App) buildPolicy(rejectLabels, allowLabels []string) (map[string]lacuna.Action, error) {
	policy := make(map[string]lacuna.Action, len(rejectLabels)+len(allowLabels))
	for _, lbl := range rejectLabels {
		if !labels.Valid(lbl) {
			return nil, newUsageError(fmt.Sprintf("unknown label %q in --reject-label", lbl), "run '"+a.name+" model labels' to list valid labels")
		}
		policy[lbl] = lacuna.Reject
	}
	for _, lbl := range allowLabels {
		if !labels.Valid(lbl) {
			return nil, newUsageError(fmt.Sprintf("unknown label %q in --allow-label", lbl), "run '"+a.name+" model labels' to list valid labels")
		}
		if prev, ok := policy[lbl]; ok && prev == lacuna.Reject {
			return nil, newUsageError(fmt.Sprintf("label %q cannot appear in both --reject-label and --allow-label", lbl), "")
		}
		policy[lbl] = lacuna.Allow
	}
	return policy, nil
}

func buildMaskFunc(style, staticText, open, closeDelim string) (lacuna.MaskFunc, error) {
	switch style {
	case "", "static":
		if staticText == "" {
			return nil, nil
		}
		return lacuna.StaticMask(staticText), nil
	case "labeled":
		return lacuna.LabeledMask(open, closeDelim), nil
	case "numbered":
		return lacuna.NumberedMask(open, "_", closeDelim), nil
	default:
		return nil, newUsageError(fmt.Sprintf("invalid --mask-style %q", style), "valid values: static, labeled, numbered")
	}
}

func decideFromPolicy(policy map[string]lacuna.Action) func(int, lacuna.Span) lacuna.Action {
	if len(policy) == 0 {
		return nil
	}
	return func(_ int, span lacuna.Span) lacuna.Action {
		if act, ok := policy[span.Label]; ok {
			return act
		}
		return lacuna.Mask
	}
}

func byteToRuneOffset(text string, byteOff int) int {
	if byteOff <= 0 {
		return 0
	}
	if byteOff > len(text) {
		byteOff = len(text)
	}
	return utf8.RuneCountInString(text[:byteOff])
}

func actionName(a lacuna.Action) string {
	switch a {
	case lacuna.Mask:
		return "mask"
	case lacuna.Reject:
		return "reject"
	case lacuna.Reference:
		return "reference"
	case lacuna.Allow:
		return "allow"
	default:
		return "unknown"
	}
}

type jsonFinding struct {
	Label      string  `json:"label"`
	Start      int     `json:"start"`
	End        int     `json:"end"`
	RuneStart  int     `json:"rune_start"`
	RuneEnd    int     `json:"rune_end"`
	Confidence float32 `json:"confidence"`
	Action     string  `json:"action"`
}

type jsonScanFile struct {
	File      string        `json:"file"`
	Action    string        `json:"action"`
	Unlocated bool          `json:"unlocated"`
	Findings  []jsonFinding `json:"findings"`
}

func (a *App) scanCommand() *cobra.Command {
	var inlineText string
	var contextLine string
	var failOnFinding bool
	var pf policyFlags

	cmd := a.command(&cobra.Command{
		Use:   "scan [file...]",
		Short: "Analyze files, stdin, or inline text for secrets",
		Long:  "Analyze files, stdin (or '-'), or --text for secrets without modifying files.\nRaw secret text is never printed in findings. Exit status is 0 when clean, 1 when findings or unlocated warnings occur, and 2 on error.",
		Example: strings.Join([]string{
			"  " + a.name + " scan ./deploy.log",
			"  git diff | " + a.name + " scan --context \"$ git diff\"",
			"  " + a.name + " -j scan ./a.txt ./b.txt",
			"  " + a.name + " scan --reject-label PRIVATE_KEY_MATERIAL ./config.yaml",
		}, "\n"),
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			rejects := pf.rejectLabels
			if !cmd.Flags().Changed("reject-label") {
				rejects = a.effective.RejectLabels
			}
			allows := pf.allowLabels
			if !cmd.Flags().Changed("allow-label") {
				allows = a.effective.AllowLabels
			}
			policy, err := a.buildPolicy(rejects, allows)
			if err != nil {
				return err
			}

			docs, err := a.readInputs(args, inlineText, cmd.Flags().Changed("text"))
			if err != nil {
				return err
			}
			engine, err := a.openEngine(cmd.Context())
			if err != nil {
				return err
			}
			defer engine.Close(context.Background())

			scope, err := engine.NewScope()
			if err != nil {
				return newRunError("failed to open scan scope", "", err)
			}
			defer scope.Close()

			units := make([]lacuna.Unit, len(docs))
			for i, d := range docs {
				units[i] = lacuna.Unit{Text: d.Text, Context: contextLine}
			}
			evidences, err := scope.Analyze(cmd.Context(), units)
			if err != nil {
				return newRunError("scan failed", "", err)
			}

			results := make([]jsonScanFile, len(docs))
			totalFindings := 0
			anyBlocked := false
			anyDetected := false
			anyUnlocated := false

			for i, d := range docs {
				ev := evidences[i]
				fileAction := "allow"
				findings := make([]jsonFinding, 0, len(ev.Spans))
				for _, sp := range ev.Spans {
					act := lacuna.Mask
					if p, ok := policy[sp.Label]; ok {
						act = p
					}
					findings = append(findings, jsonFinding{
						Label:      sp.Label,
						Start:      sp.Start,
						End:        sp.End,
						RuneStart:  byteToRuneOffset(d.Text, sp.Start),
						RuneEnd:    byteToRuneOffset(d.Text, sp.End),
						Confidence: sp.Confidence,
						Action:     actionName(act),
					})
					if act == lacuna.Reject {
						fileAction = "reject"
						anyBlocked = true
						anyDetected = true
					} else if act != lacuna.Allow {
						if fileAction != "reject" {
							fileAction = "redact"
						}
						anyDetected = true
					}
				}
				if ev.Unlocated {
					fileAction = "reject"
					anyUnlocated = true
					anyBlocked = true
					anyDetected = true
				}
				totalFindings += len(findings)
				results[i] = jsonScanFile{
					File:      d.Name,
					Action:    fileAction,
					Unlocated: ev.Unlocated,
					Findings:  findings,
				}
			}

			if a.globals.json {
				if err := writeJSON(a.stdout, map[string]any{
					"tier":      matrix.ActiveTier().String(),
					"files":     results,
					"findings":  totalFindings,
					"unlocated": anyUnlocated,
					"blocked":   anyBlocked,
				}); err != nil {
					return err
				}
			} else {
				st := styles{enabled: a.stdoutColor()}
				if totalFindings == 0 && !anyUnlocated {
					fmt.Fprintf(a.stdout, "%s no secrets detected (%d input(s))\n", st.ok("clean:"), len(docs))
				} else {
					tw := newTable(a.stdout)
					fmt.Fprintln(tw, "FILE\tACTION\tLABEL\tBYTES\tCONFIDENCE")
					for _, r := range results {
						if r.Unlocated && len(r.Findings) == 0 {
							fmt.Fprintf(tw, "%s\t%s\t%s\t-\t-\n", r.File, st.warn("reject"), "UNLOCATED_WARNING")
							continue
						}
						for _, f := range r.Findings {
							fmt.Fprintf(tw, "%s\t%s\t%s\t%d..%d\t%.4f\n", r.File, f.Action, f.Label, f.Start, f.End, f.Confidence)
						}
						if r.Unlocated {
							fmt.Fprintf(tw, "%s\t%s\t%s\t-\t-\n", r.File, st.warn("reject"), "UNLOCATED_WARNING")
						}
					}
					if err := tw.Flush(); err != nil {
						return err
					}
				}
			}

			if failOnFinding && anyDetected {
				return newExitError(exitFinding)
			}
			return nil
		},
	})

	f := cmd.Flags()
	f.StringVar(&inlineText, "text", "", "Scan an inline text string (avoid passing production secrets via shell arguments)")
	f.StringVar(&contextLine, "context", "", "Optional single-line context header for short inputs")
	f.BoolVar(&failOnFinding, "fail-on-finding", true, "Exit with code 1 when any finding or unlocated warning occurs")
	f.StringSliceVar(&pf.rejectLabels, "reject-label", nil, "Labels to mark as rejected (repeatable)")
	f.StringSliceVar(&pf.allowLabels, "allow-label", nil, "Labels to allow unchanged (repeatable)")
	return cmd
}

type jsonRedactFile struct {
	File    string `json:"file"`
	Changed bool   `json:"changed"`
	Written bool   `json:"written"`
	Text    string `json:"text,omitempty"`
}

func (a *App) redactCommand() *cobra.Command {
	var inlineText string
	var contextLine string
	var inPlace bool
	var dryRun bool
	var check bool
	var mf maskFlags
	var pf policyFlags

	cmd := a.command(&cobra.Command{
		Use:   "redact [file...]",
		Short: "Replace detected secrets with customizable masks",
		Long:  "Detect and permanently replace secrets using static, labeled, or numbered masks.\nWithout --in-place, redacted text is written to stdout (single input only unless --json is set).",
		Example: strings.Join([]string{
			"  cat app.log | " + a.name + " redact",
			"  " + a.name + " redact --mask-style labeled ./app.log",
			"  " + a.name + " redact --mask-style numbered --mask-open '<REDACTED_' --mask-close '>' ./app.log",
			"  " + a.name + " redact --in-place --dry-run ./a.log ./b.log",
		}, "\n"),
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			if inPlace && cmd.Flags().Changed("text") {
				return newUsageError("cannot combine --in-place with --text", "pass file paths for --in-place")
			}
			if inPlace && (len(args) == 0 || slices.Contains(args, "-")) {
				return newUsageError("--in-place requires file path arguments", "pass one or more files instead of stdin")
			}
			if !inPlace && !a.globals.json && len(args) > 1 {
				return newUsageError("redacting multiple files to stdout requires --in-place or --json", "pass --in-place to rewrite files or -j for structured JSON output")
			}

			maskText := mf.mask
			if !cmd.Flags().Changed("mask") {
				maskText = a.effective.Mask
			}
			maskStyle := mf.maskStyle
			if !cmd.Flags().Changed("mask-style") {
				maskStyle = a.effective.MaskStyle
			}
			maskOpen := mf.maskOpen
			if !cmd.Flags().Changed("mask-open") {
				maskOpen = a.effective.MaskOpen
			}
			maskClose := mf.maskClose
			if !cmd.Flags().Changed("mask-close") {
				maskClose = a.effective.MaskClose
			}
			rejects := pf.rejectLabels
			if !cmd.Flags().Changed("reject-label") {
				rejects = a.effective.RejectLabels
			}
			allows := pf.allowLabels
			if !cmd.Flags().Changed("allow-label") {
				allows = a.effective.AllowLabels
			}

			policy, err := a.buildPolicy(rejects, allows)
			if err != nil {
				return err
			}
			maskFn, err := buildMaskFunc(maskStyle, maskText, maskOpen, maskClose)
			if err != nil {
				return err
			}

			docs, err := a.readInputs(args, inlineText, cmd.Flags().Changed("text"))
			if err != nil {
				return err
			}
			engine, err := a.openEngine(cmd.Context())
			if err != nil {
				return err
			}
			defer engine.Close(context.Background())

			scope, err := engine.NewScope()
			if err != nil {
				return newRunError("failed to open redaction scope", "", err)
			}
			defer scope.Close()

			units := make([]lacuna.Unit, len(docs))
			for i, d := range docs {
				units[i] = lacuna.Unit{Text: d.Text, Context: contextLine}
			}
			prot, err := scope.Protect(cmd.Context(), units, lacuna.Rules{
				Decide: decideFromPolicy(policy),
				Mask:   maskFn,
			})
			var refusal *lacuna.Rejected
			if errors.As(err, &refusal) {
				names := make([]string, 0, len(refusal.Units))
				for _, idx := range refusal.Units {
					if idx >= 0 && idx < len(docs) {
						names = append(names, docs[idx].Name)
					}
				}
				return &cliError{
					code: exitFinding,
					msg:  fmt.Sprintf("content rejected (%s)", strings.Join(names, ", ")),
					hint: "a finding matched --reject-label or an unlocated warning prevented safe masking",
				}
			}
			if err != nil {
				return newRunError("redaction failed", "", err)
			}
			defer prot.Close()

			texts := prot.Texts()
			outFiles := make([]jsonRedactFile, len(docs))
			anyChanged := false
			for i, d := range docs {
				changed := texts[i] != d.Text
				if changed {
					anyChanged = true
				}
				written := false
				if inPlace && changed && !dryRun {
					perm := d.Perm
					if perm == 0 {
						perm = 0o644
					}
					if err := atomicWriteFile(d.Path, []byte(texts[i]), perm); err != nil {
						return newRunError(fmt.Sprintf("failed to rewrite %s", d.Path), "", err)
					}
					written = true
				}
				entry := jsonRedactFile{
					File:    d.Name,
					Changed: changed,
					Written: written,
				}
				if !inPlace {
					entry.Text = texts[i]
				}
				outFiles[i] = entry
			}

			if a.globals.json {
				if err := writeJSON(a.stdout, map[string]any{
					"tier":    matrix.ActiveTier().String(),
					"changed": anyChanged,
					"dry_run": dryRun,
					"files":   outFiles,
				}); err != nil {
					return err
				}
			} else if inPlace {
				tw := newTable(a.stdout)
				fmt.Fprintln(tw, "FILE\tSTATUS")
				for _, f := range outFiles {
					status := "unchanged"
					if f.Changed && dryRun {
						status = "would-redact"
					} else if f.Written {
						status = "redacted"
					}
					fmt.Fprintf(tw, "%s\t%s\n", f.File, status)
				}
				if err := tw.Flush(); err != nil {
					return err
				}
			} else {
				if _, err := io.WriteString(a.stdout, texts[0]); err != nil {
					return err
				}
			}

			if check && anyChanged {
				return newExitError(exitFinding)
			}
			return nil
		},
	})

	f := cmd.Flags()
	f.StringVar(&inlineText, "text", "", "Redact an inline text string (avoid passing production secrets via shell arguments)")
	f.StringVar(&contextLine, "context", "", "Optional single-line context header for short inputs")
	f.StringVar(&mf.mask, "mask", lacuna.Marker, "Static replacement text when --mask-style=static")
	f.StringVar(&mf.maskStyle, "mask-style", "static", "Mask format: static, labeled, or numbered")
	f.StringVar(&mf.maskOpen, "mask-open", "<REDACTED_", "Opening delimiter for labeled and numbered masks")
	f.StringVar(&mf.maskClose, "mask-close", ">", "Closing delimiter for labeled and numbered masks")
	f.StringSliceVar(&pf.rejectLabels, "reject-label", nil, "Labels that reject the entire request (repeatable)")
	f.StringSliceVar(&pf.allowLabels, "allow-label", nil, "Labels to leave unchanged (repeatable)")
	f.BoolVarP(&inPlace, "in-place", "i", false, "Atomically rewrite input files in place")
	f.BoolVar(&dryRun, "dry-run", false, "Preview which files would be modified without writing")
	f.BoolVar(&check, "check", false, "Exit with code 1 if any redaction occurred")
	return cmd
}
