package detect

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	// MaxSpans bounds intermediate findings before overlapping windows are merged.
	MaxSpans     = 65536
	trigger      = 512
	chunkRunes   = 650
	overlapRunes = 150
	contextRunes = 120
)

// ErrLimit means the complete result exceeds the maximum evidence size.
var ErrLimit = errors.New("lacuna: evidence exceeds limit")

// PlannedWindow pairs one window's encoded text with its byte offset in the
// originating unit (negative when a context prefix precedes the body).
type PlannedWindow struct {
	Window EncodedWindow
	Offset int
}

// PlanContext checks whether contextText forms a valid single-window prefix
// around text, returning the planned combined window (including any tokens
// computed during the single-window check to avoid re-tokenization).
func (d *Detector) PlanContext(text, contextText string) (PlannedWindow, bool) {
	if contextText == "" || text == "" || len(text) > trigger*d.tok.maxBytes {
		return PlannedWindow{}, false
	}
	line, _, _ := strings.Cut(contextText, "\n")
	line = strings.TrimSpace(line)
	end, _ := advance(line, contextRunes)
	prefix := strings.TrimRightFunc(line[:end], unicode.IsSpace)
	if prefix == "" {
		return PlannedWindow{}, false
	}
	combined := prefix + "\n" + text
	toks, ok := d.singleTokens(combined)
	if !ok {
		return PlannedWindow{}, false
	}
	return PlannedWindow{
		Window: EncodedWindow{Text: combined, tokens: toks},
		Offset: -len(prefix) - 1,
	}, true
}

// PlanBody plans the complete v10 windows for text without context prefix,
// carrying forward any tokens computed by the single-window check.
func (d *Detector) PlanBody(text string) []PlannedWindow {
	if text == "" {
		return nil
	}
	if len(text) <= chunkRunes {
		return []PlannedWindow{{Window: EncodedWindow{Text: text}, Offset: 0}}
	}
	if toks, ok := d.singleTokens(text); ok {
		return []PlannedWindow{{Window: EncodedWindow{Text: text, tokens: toks}, Offset: 0}}
	}
	var out []PlannedWindow
	for start := 0; start < len(text); {
		end, next := chunk(text[start:])
		out = append(out, PlannedWindow{
			Window: EncodedWindow{Text: text[start : start+end]},
			Offset: start,
		})
		start += next
	}
	return out
}

// Rebase merges window evidence e at byte offset into out. It returns true when
// an unlocated warning or a span crossing offset < 0 makes a context-prefixed
// scan ambiguous (requiring a bare body scan).
func Rebase(out *Evidence, e Evidence, offset int) (bool, error) {
	out.Unlocated = out.Unlocated || e.Unlocated
	ambiguous := e.Unlocated
	for _, span := range e.Spans {
		span.Start += offset
		span.End += offset
		if span.Start < 0 {
			ambiguous = true
			if span.End <= 0 {
				continue
			}
			span.Start = 0
		}
		if len(out.Spans) >= MaxSpans {
			return false, ErrLimit
		}
		out.Spans = append(out.Spans, span)
	}
	return ambiguous, nil
}

// Finalize sorts and deduplicates rebased spans in place.
func Finalize(out *Evidence) {
	out.Spans = distinct(out.Spans)
}

// Analyze plans complete windows and rebases findings into text. The callback
// may share a cached result with other requests, so its slices are read-only.
func (d *Detector) Analyze(ctx context.Context, text, contextText string, window func(context.Context, string) (Evidence, error)) (Evidence, error) {
	if err := ctx.Err(); err != nil {
		return Evidence{}, err
	}
	if !utf8.ValidString(text) || !utf8.ValidString(contextText) {
		return Evidence{}, errInput
	}
	if text == "" {
		return Evidence{}, nil
	}

	var out Evidence
	scan := func(s string, offset int) (bool, error) {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		e, err := window(ctx, s)
		if err != nil {
			return false, err
		}
		if err := ctx.Err(); err != nil {
			return false, err
		}
		return Rebase(&out, e, offset)
	}

	if pw, ok := d.PlanContext(text, contextText); ok {
		ambiguous, err := scan(pw.Window.Text, pw.Offset)
		if err != nil {
			return Evidence{}, err
		}
		if !ambiguous {
			out.Spans = distinct(out.Spans)
			return out, nil
		}
	}

	for _, pw := range d.PlanBody(text) {
		if _, err := scan(pw.Window.Text, pw.Offset); err != nil {
			return Evidence{}, err
		}
	}
	out.Spans = distinct(out.Spans)
	return out, nil
}

// singleTokens reports whether text fits within trigger tokens, returning the
// encoded tokens when encoding had to run so callers can reuse them.
func (d *Detector) singleTokens(text string) ([]token, bool) {
	// A byte can yield at most one fallback token and one synthetic metaspace.
	if len(text) <= (trigger-2)/2 {
		return nil, true
	}
	if len(text) > trigger*d.tok.maxBytes {
		return nil, false
	}
	toks := d.tok.encode(text, trigger)
	return toks, toks != nil
}

// advance returns the byte offset and count after at most n Unicode runes.
func advance(text string, n int) (offset, count int) {
	for offset < len(text) && count < n {
		_, width := utf8.DecodeRuneInString(text[offset:])
		offset += width
		count++
	}
	return offset, count
}

// chunk follows the v10 newline-aware overlap rule using bounded storage.
func chunk(text string) (end, next int) {
	end, n := advance(text, chunkRunes)
	// Four-byte fallback characters can overflow the 2048-token graph.
	// Every added token consumes at least one rune and can introduce at most
	// one extra metaspace, so four tokens per rune plus BOS, EOS and one
	// initial metaspace is a safe upper bound.
	if end+n+2 > maxTokens && end+3+strings.Count(text[:end], "\n") > maxTokens {
		end, n = advance(text, (maxTokens-3)/utf8.UTFMax)
	}
	if end == len(text) {
		return end, end
	}
	search, _ := advance(text, (chunkRunes-overlapRunes)/2)
	if rel := strings.LastIndexByte(text[search:end], '\n'); rel >= 0 {
		end = search + rel + 1
		n = utf8.RuneCountInString(text[:end])
	}
	next, _ = advance(text, n-overlapRunes)
	if rel := strings.IndexByte(text[next:end], '\n'); rel >= 0 && next+rel+1 < end {
		next += rel + 1
	}
	return end, next
}

// Keep each window's original ranges and confidence until policy has run.
// Combining overlapping spans can invent an exact match for a trusted field.
func distinct(spans []Span) []Span {
	if len(spans) < 2 {
		return spans
	}
	slices.SortFunc(spans, func(a, b Span) int {
		return cmp.Or(cmp.Compare(a.Start, b.Start), cmp.Compare(a.Label, b.Label), cmp.Compare(a.End, b.End), cmp.Compare(b.Confidence, a.Confidence))
	})
	return slices.Compact(spans)
}
