// Package detect implements tokenization and window-level inference for
// Lacuna v10. Callers must verify the model bundle before invoking Open.
package detect

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/nmeilick/go-lacuna/labels"
)

const (
	tokenBytes = 16
	maxTokens  = 2048
	tagCount   = 21
)

var categories = labels.Order()

// Span is a finding at the UTF-8 byte interval [Start, End).
type Span struct {
	Start, End int
	Label      string
	Confidence float32
}

// Evidence retains overlapping labels for the policy layer. An unlocated
// warning survives aggregation even when another window has precise findings.
type Evidence struct {
	Spans     []Span
	Unlocated bool
}

// Model runs one complete, unpadded sequence at a time.
type Model interface {
	Run(context.Context, []int, []int) (emissions, rubric, boundary []float32, err error)
}

// BatchModel runs one or more unpadded windows packed contiguously with lazy
// span and byte-boundary head evaluation gated by needSpan.
type BatchModel interface {
	RunBatch(
		ctx context.Context,
		ids [][]int,
		chars [][]int,
		needSpan func(rubric [4]float32) bool,
		decode func(win int, rubric [4]float32, emissions []float32, boundary func() ([]float32, error)) error,
	) error
}

// EncodedWindow carries a window's text together with optional pre-tokenized
// tokens so a window tested by single() is never tokenized a second time.
type EncodedWindow struct {
	Text   string
	tokens []token
}

// TokenCount returns the number of tokens if already encoded, else 0.
func (w EncodedWindow) TokenCount() int { return len(w.tokens) }

// Detector holds read-only tokenizer and conditional random field parameters.
type Detector struct {
	tok        *tokenizer
	start, end [tagCount]float32
	transition [tagCount][tagCount]float32 // indexed by destination, then source
}

var (
	errCRF    = errors.New("lacuna: invalid transition parameters")
	errInput  = errors.New("lacuna: invalid model input")
	errOutput = errors.New("lacuna: invalid model output")
)

// Open compiles the authenticated v10 tokenizer and transition data.
func Open(tokenizer, crf []byte) (*Detector, error) {
	var spec struct {
		Start       []float32 `json:"start_transitions"`
		End         []float32 `json:"end_transitions"`
		Transitions [][]float32
	}
	if err := json.Unmarshal(crf, &spec); err != nil || len(spec.Start) != tagCount || len(spec.End) != tagCount || len(spec.Transitions) != tagCount {
		return nil, errCRF
	}
	d := &Detector{}
	copy(d.start[:], spec.Start)
	copy(d.end[:], spec.End)
	for from, row := range spec.Transitions {
		if len(row) != tagCount {
			return nil, errCRF
		}
		for to, v := range row {
			d.transition[to][from] = v
		}
	}
	t, err := loadTokenizer(tokenizer)
	if err != nil {
		return nil, err
	}
	d.tok = t
	return d, nil
}

func features(text string, tokens []token) ([]int, []int) {
	ids := make([]int, len(tokens))
	chars := make([]int, len(tokens)*tokenBytes)
	for i, t := range tokens {
		ids[i] = t.id
		body := text[t.start:t.end]
		row := chars[i*tokenBytes:][:tokenBytes]
		for k := range row {
			switch {
			case k >= len(body):
				row[k] = 256
			case len(body) > tokenBytes && k >= tokenBytes/2:
				row[k] = int(body[len(body)-tokenBytes+k])
			default:
				row[k] = int(body[k])
			}
		}
	}
	return ids, chars
}

func rubricPasses(rubric [4]float32) bool {
	if !finite(rubric[:]) {
		return true // force decode path to surface errOutput cleanly
	}
	real, decoy := sigmoid(rubric[0]), sigmoid(rubric[1])
	return !(real < 0.45 || (decoy >= 0.5 && decoy > real))
}

// Encode validates and tokenizes one window if not already tokenized.
func (d *Detector) Encode(w *EncodedWindow) error {
	if len(w.tokens) > 0 {
		return nil
	}
	if len(w.Text) > d.tok.maxBytes*maxTokens || !utf8.ValidString(w.Text) {
		return errInput
	}
	toks := d.tok.encode(w.Text, maxTokens)
	if toks == nil {
		return errInput
	}
	w.tokens = toks
	return nil
}

// Window classifies one whole window using either a BatchModel (preferred,
// skipping span/boundary heads on clean text) or a legacy Model.
func (d *Detector) Window(ctx context.Context, text string, model Model) (Evidence, error) {
	if bm, ok := model.(BatchModel); ok {
		res, winErrs, err := d.WindowBatch(ctx, []EncodedWindow{{Text: text}}, bm)
		if err != nil {
			return Evidence{}, err
		}
		if winErrs[0] != nil {
			return Evidence{}, winErrs[0]
		}
		return res[0], nil
	}
	if err := ctx.Err(); err != nil {
		return Evidence{}, err
	}
	if len(text) > d.tok.maxBytes*maxTokens || !utf8.ValidString(text) {
		return Evidence{}, errInput
	}
	tokens := d.tok.encode(text, maxTokens)
	if tokens == nil {
		return Evidence{}, errInput
	}
	ids, chars := features(text, tokens)
	em, rubric, edges, err := model.Run(ctx, ids, chars)
	if err != nil {
		return Evidence{}, err
	}
	if err := ctx.Err(); err != nil {
		return Evidence{}, err
	}
	if len(em) != len(ids)*tagCount || len(rubric) != 4 || len(edges) != len(chars) || !finite(em) || !finite(rubric) || !finite(edges) {
		return Evidence{}, errOutput
	}
	var rub4 [4]float32
	copy(rub4[:], rubric)
	return d.decodeWindow(text, tokens, rub4, em, func() ([]float32, error) { return edges, nil })
}

// WindowBatch classifies one or more pre-validated windows packed into a single
// BatchModel invocation, skipping span, Viterbi, and boundary heads on clean
// windows and skipping boundary evaluation on windows without candidate spans.
// Per-window decode or non-finite output errors are reported in winErrs so a
// bad window never poisons valid sibling windows in a shared batch.
func (d *Detector) WindowBatch(ctx context.Context, windows []EncodedWindow, model BatchModel) ([]Evidence, []error, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if len(windows) == 0 {
		return nil, nil, nil
	}
	ids := make([][]int, len(windows))
	chars := make([][]int, len(windows))
	for i := range windows {
		if err := d.Encode(&windows[i]); err != nil {
			return nil, nil, err
		}
		ids[i], chars[i] = features(windows[i].Text, windows[i].tokens)
	}
	results := make([]Evidence, len(windows))
	winErrs := make([]error, len(windows))
	err := model.RunBatch(ctx, ids, chars, rubricPasses,
		func(w int, rubric [4]float32, em []float32, boundary func() ([]float32, error)) error {
			if !finite(rubric[:]) {
				winErrs[w] = errOutput
				return nil
			}
			if em == nil {
				return nil
			}
			if len(em) != len(ids[w])*tagCount || !finite(em) {
				winErrs[w] = errOutput
				return nil
			}
			ev, derr := d.decodeWindow(windows[w].Text, windows[w].tokens, rubric, em, boundary)
			if derr != nil {
				if ctx.Err() != nil {
					return ctx.Err()
				}
				winErrs[w] = derr
				return nil
			}
			results[w] = ev
			return nil
		})
	if err != nil {
		return nil, nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	return results, winErrs, nil
}

func (d *Detector) decodeWindow(text string, tokens []token, rubric [4]float32, em []float32, boundary func() ([]float32, error)) (Evidence, error) {
	real, decoy := sigmoid(rubric[0]), sigmoid(rubric[1])
	if real < 0.45 || (decoy >= 0.5 && decoy > real) {
		return Evidence{}, nil
	}
	path := d.viterbi(em)
	type spanCand struct {
		first, end int
		label      uint8
		confidence float32
	}
	var cands []spanCand
	for i := 1; i < len(path)-1; {
		if path[i] == 0 {
			i++
			continue
		}
		label := (path[i] - 1) / 2
		first := i
		var confidence float32
		for i < len(path)-1 && path[i] != 0 && (path[i]-1)/2 == label {
			// A repeated beginning tag continues a run only on adjacent bytes.
			if i > first && path[i]%2 == 1 && tokens[i].start != tokens[i-1].end {
				break
			}
			confidence += secretProbability(em[i*tagCount:][:tagCount])
			i++
		}
		confidence /= float32(i - first)
		if confidence < 0.50 {
			continue
		}
		cands = append(cands, spanCand{first, i, label, confidence})
	}
	var result Evidence
	if len(cands) > 0 {
		edges, err := boundary()
		if err != nil {
			return Evidence{}, err
		}
		if len(edges) != len(tokens)*tokenBytes || !finite(edges) {
			return Evidence{}, errOutput
		}
		for _, c := range cands {
			start, end := boundaries(text, tokens[c.first:c.end], edges[c.first*tokenBytes:c.end*tokenBytes])
			if start < end {
				result.Spans = append(result.Spans, Span{start, end, categories[c.label], c.confidence})
			}
		}
	}
	result.Unlocated = len(result.Spans) == 0 && real >= 0.75
	return result, nil
}

func finite(values []float32) bool {
	for _, v := range values {
		if math.Float32bits(v)&0x7f800000 == 0x7f800000 {
			return false
		}
	}
	return true
}

func sigmoid(v float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-min(max(v, -30), 30)))))
}

func secretProbability(row []float32) float32 {
	largest := slices.Max(row)
	outside := float32(math.Exp(float64(row[0] - largest)))
	total := outside
	for _, v := range row[1:] {
		total += float32(math.Exp(float64(v - largest)))
	}
	return 1 - outside/total
}

// viterbi selects the best complete tag sequence, including both special tokens.
func (d *Detector) viterbi(em []float32) []uint8 {
	n := len(em) / tagCount
	back := make([][tagCount]uint8, n)
	var score, next [tagCount]float32
	for j := range tagCount {
		score[j] = d.start[j] + em[j]
	}
	for i := 1; i < n; i++ {
		for j := range tagCount {
			col := &d.transition[j]
			best := score[0] + col[0]
			for k := 1; k < tagCount; k++ {
				if v := score[k] + col[k]; v > best {
					best = v
					back[i][j] = uint8(k)
				}
			}
			next[j] = best + em[i*tagCount+j]
		}
		score = next
	}
	path := make([]uint8, n)
	best := score[0] + d.end[0]
	for k := 1; k < tagCount; k++ {
		if v := score[k] + d.end[k]; v > best {
			best = v
			path[n-1] = uint8(k)
		}
	}
	for i := n - 1; i > 0; i-- {
		path[i-1] = back[i][path[i]]
	}
	return path
}

// boundaries maximizes the sum of character logits over one contiguous
// interval. The model sees only the first and last eight bytes of long tokens.
func boundaries(text string, tokens []token, edges []float32) (int, int) {
	left, right := 0, len(tokens)-1
	var start, end int
	for left < right {
		t := tokens[left]
		count := t.end - t.start
		width := count
		if count > tokenBytes {
			width = tokenBytes / 2
		}
		start = t.start + bestSuffix(edges[left*tokenBytes:][:width])
		if start < t.end {
			break
		}
		left++
	}
	for left < right {
		t := tokens[right]
		width := t.end - t.start
		row := edges[right*tokenBytes:][:tokenBytes]
		if width > tokenBytes {
			width = tokenBytes / 2
			row = row[width:]
		}
		end = t.end - width + bestPrefix(row[:width])
		if end > t.start {
			break
		}
		right--
	}
	if left == right {
		t := tokens[left]
		row := edges[left*tokenBytes:][:tokenBytes]
		if width := t.end - t.start; width > tokenBytes {
			start = t.start + bestSuffix(row[:tokenBytes/2])
			end = t.end - tokenBytes/2 + bestPrefix(row[tokenBytes/2:])
		} else {
			a, b := bestInterval(row[:width])
			start, end = t.start+a, t.start+b
		}
	}
	if start >= end {
		return 0, 0
	}
	// A byte prediction can split a UTF-8 character or a multi-codepoint
	// grapheme cluster (combining marks, variation selectors, ZWJ emoji).
	// Rounding outward ensures masking never leaves part of a touched character.
	for !utf8.RuneStart(text[start]) {
		start--
	}
	for start > 0 {
		r, _ := utf8.DecodeRuneInString(text[start:])
		if !isGraphemeExtender(r) {
			break
		}
		prev, w := utf8.DecodeLastRuneInString(text[:start])
		start -= w
		// If we just stepped onto a ZWJ, also include the character before it.
		for prev == '\u200d' && start > 0 {
			prev, w = utf8.DecodeLastRuneInString(text[:start])
			start -= w
		}
	}
	for end < len(text) && !utf8.RuneStart(text[end]) {
		end++
	}
	for end < len(text) {
		r, w := utf8.DecodeRuneInString(text[end:])
		if !isGraphemeExtender(r) {
			break
		}
		end += w
		if r == '\u200d' && end < len(text) {
			_, w2 := utf8.DecodeRuneInString(text[end:])
			end += w2
		}
	}
	start = end - len(strings.TrimLeftFunc(text[start:end], unicode.IsSpace))
	end = start + len(strings.TrimRightFunc(text[start:end], unicode.IsSpace))
	return start, end
}

func isGraphemeExtender(r rune) bool {
	return r == '\u200d' || r == '\ufe0e' || r == '\ufe0f' || unicode.Is(unicode.Mn, r) || unicode.Is(unicode.Me, r)
}

func bestSuffix(row []float32) int {
	var best, sum float64
	pos := len(row)
	for i := len(row) - 1; i >= 0; i-- {
		sum += float64(row[i])
		if sum >= best {
			best, pos = sum, i
		}
	}
	return pos
}

func bestPrefix(row []float32) int {
	var best, sum float64
	pos := 0
	for i, v := range row {
		sum += float64(v)
		if sum >= best {
			best, pos = sum, i+1
		}
	}
	return pos
}

func bestInterval(row []float32) (start, end int) {
	var best, sum float64
	left := 0
	for i, v := range row {
		if sum < 0 {
			left, sum = i, 0
		}
		sum += float64(v)
		if sum > best {
			best, start, end = sum, left, i+1
		}
	}
	return start, end
}
