package cli

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"

	"github.com/spf13/cobra"

	lacuna "github.com/nmeilick/go-lacuna"
	"github.com/nmeilick/go-lacuna/internal/matrix"
)

type serveRequest struct {
	ID           any      `json:"id,omitempty"`
	Text         string   `json:"text"`
	Context      string   `json:"context,omitempty"`
	Redact       bool     `json:"redact,omitempty"`
	Mask         string   `json:"mask,omitempty"`
	MaskStyle    string   `json:"mask_style,omitempty"`
	MaskOpen     string   `json:"mask_open,omitempty"`
	MaskClose    string   `json:"mask_close,omitempty"`
	RejectLabels []string `json:"reject_labels,omitempty"`
	AllowLabels  []string `json:"allow_labels,omitempty"`
}

type serveResponse struct {
	ID        any           `json:"id,omitempty"`
	Action    string        `json:"action,omitempty"`
	Unlocated bool          `json:"unlocated,omitempty"`
	Findings  []jsonFinding `json:"findings,omitempty"`
	Text      *string       `json:"text,omitempty"`
	Error     string        `json:"error,omitempty"`
}

func (a *App) serveCommand() *cobra.Command {
	var concurrency int

	cmd := a.command(&cobra.Command{
		Use:   "serve",
		Short: "Run a persistent warm NDJSON inference worker over stdin and stdout",
		Long:  "Load the pinned v10 INT8 model once and process one JSON request object per line from stdin, writing one compact JSON response object per line to stdout.\n\nEach request accepts: text (required), context, redact, mask, mask_style, mask_open, mask_close, reject_labels, allow_labels, and optional id echoed in the response.",
		Args:  noArgs,
		Example: strings.Join([]string{
			"  printf '{\"text\":\"Password: example\"}\\n' | " + a.name + " serve",
			"  " + a.name + " serve --concurrency 8",
		}, "\n"),
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			if concurrency < 1 || concurrency > 64 {
				return newUsageError(fmt.Sprintf("invalid --concurrency %d", concurrency), "valid range: 1..64")
			}
			engine, err := a.openEngineWithConcurrency(cmd.Context(), concurrency)
			if err != nil {
				return err
			}
			defer engine.Close(context.Background())

			a.diagf(1, "serve ready (tier=%s, concurrency=%d)", matrix.ActiveTier(), concurrency)

			ctx := cmd.Context()
			rd := bufio.NewReaderSize(a.stdin, 64<<10)
			var outMu sync.Mutex
			writeResp := func(resp serveResponse) error {
				raw, err := json.Marshal(resp)
				if err != nil {
					return err
				}
				raw = append(raw, '\n')
				outMu.Lock()
				defer outMu.Unlock()
				_, err = a.stdout.Write(raw)
				return err
			}

			processLine := func(line []byte) serveResponse {
				var req serveRequest
				if err := json.Unmarshal(line, &req); err != nil {
					return serveResponse{Error: "invalid JSON request: " + err.Error()}
				}
				rejects := req.RejectLabels
				if len(rejects) == 0 {
					rejects = a.effective.RejectLabels
				}
				allows := req.AllowLabels
				if len(allows) == 0 {
					allows = a.effective.AllowLabels
				}
				policy, err := a.buildPolicy(rejects, allows)
				if err != nil {
					return serveResponse{ID: req.ID, Error: err.Error()}
				}
				scope, err := engine.NewScope()
				if err != nil {
					return serveResponse{ID: req.ID, Error: err.Error()}
				}
				defer scope.Close()

				unit := []lacuna.Unit{{Text: req.Text, Context: req.Context}}
				if req.Redact {
					style := req.MaskStyle
					if style == "" {
						style = a.effective.MaskStyle
					}
					mask := req.Mask
					if mask == "" {
						mask = a.effective.Mask
					}
					open := req.MaskOpen
					if open == "" {
						open = a.effective.MaskOpen
					}
					closeDelim := req.MaskClose
					if closeDelim == "" {
						closeDelim = a.effective.MaskClose
					}
					maskFn, err := buildMaskFunc(style, mask, open, closeDelim)
					if err != nil {
						return serveResponse{ID: req.ID, Error: err.Error()}
					}
					prot, err := scope.Protect(ctx, unit, lacuna.Rules{
						Decide: decideFromPolicy(policy),
						Mask:   maskFn,
					})
					var refusal *lacuna.Rejected
					if errors.As(err, &refusal) {
						return serveResponse{
							ID:        req.ID,
							Action:    "reject",
							Unlocated: refusal.Reason&lacuna.MissingRange != 0,
						}
					}
					if err != nil {
						return serveResponse{ID: req.ID, Error: err.Error()}
					}
					text := prot.Texts()[0]
					prot.Close()
					action := "allow"
					if text != req.Text {
						action = "redact"
					}
					return serveResponse{ID: req.ID, Action: action, Text: &text}
				}

				evs, err := scope.Analyze(ctx, unit)
				if err != nil {
					return serveResponse{ID: req.ID, Error: err.Error()}
				}
				ev := evs[0]
				action := "allow"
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
						RuneStart:  byteToRuneOffset(req.Text, sp.Start),
						RuneEnd:    byteToRuneOffset(req.Text, sp.End),
						Confidence: sp.Confidence,
						Action:     actionName(act),
					})
					if act == lacuna.Reject {
						action = "reject"
					} else if act != lacuna.Allow && action != "reject" {
						action = "redact"
					}
				}
				if ev.Unlocated {
					action = "reject"
				}
				return serveResponse{
					ID:        req.ID,
					Action:    action,
					Unlocated: ev.Unlocated,
					Findings:  findings,
				}
			}

			type readLine struct {
				data []byte
				err  error
			}
			lineCh := make(chan readLine, 1)
			go func() {
				defer close(lineCh)
				for {
					line, err := readBoundedLine(rd, lacuna.MaxInputBytes+(1<<20))
					var copied []byte
					if len(line) > 0 {
						copied = append([]byte(nil), line...)
					}
					select {
					case lineCh <- readLine{data: copied, err: err}:
					case <-ctx.Done():
						return
					}
					if err != nil {
						return
					}
				}
			}()

			if concurrency == 1 {
				for {
					select {
					case <-ctx.Done():
						return ctx.Err()
					case item, ok := <-lineCh:
						if !ok {
							return nil
						}
						if len(item.data) > 0 {
							if werr := writeResp(processLine(item.data)); werr != nil {
								return newRunError("failed to write serve response", "", werr)
							}
						}
						if errors.Is(item.err, io.EOF) {
							return nil
						}
						if item.err != nil {
							return newRunError("failed to read stdin line", "", item.err)
						}
					}
				}
			}

			sem := make(chan struct{}, concurrency)
			var wg sync.WaitGroup
			var writeErr error
			var errMu sync.Mutex
		loop:
			for {
				select {
				case <-ctx.Done():
					break loop
				case item, ok := <-lineCh:
					if !ok {
						break loop
					}
					if len(item.data) > 0 {
						payload := item.data
						select {
						case sem <- struct{}{}:
						case <-ctx.Done():
							break loop
						}
						wg.Add(1)
						go func() {
							defer wg.Done()
							defer func() { <-sem }()
							if werr := writeResp(processLine(payload)); werr != nil {
								errMu.Lock()
								if writeErr == nil {
									writeErr = werr
								}
								errMu.Unlock()
							}
						}()
					}
					if errors.Is(item.err, io.EOF) {
						break loop
					}
					if item.err != nil {
						wg.Wait()
						return newRunError("failed to read stdin line", "", item.err)
					}
				}
			}
			wg.Wait()
			if writeErr != nil {
				return newRunError("failed to write serve response", "", writeErr)
			}
			return ctx.Err()
		},
	})
	cmd.Flags().IntVar(&concurrency, "concurrency", 1, "Concurrent request goroutines sharing the engine's dynamic batcher (1..64)")
	return cmd
}

func readBoundedLine(rd *bufio.Reader, maxBytes int) ([]byte, error) {
	var buf bytes.Buffer
	for {
		chunk, isPrefix, err := rd.ReadLine()
		if len(chunk) > 0 {
			if buf.Len()+len(chunk) > maxBytes {
				return nil, lacuna.ErrLimit
			}
			buf.Write(chunk)
		}
		if err != nil {
			return bytes.TrimSpace(buf.Bytes()), err
		}
		if !isPrefix {
			return bytes.TrimSpace(buf.Bytes()), nil
		}
	}
}
