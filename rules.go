package lacuna

import (
	"cmp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

// Action is the caller's policy for one finding.
type Action uint8

const (
	// Mask replaces the finding permanently.
	Mask Action = iota
	// Reject refuses the entire request.
	Reject
	// Reference requests an opaque placeholder. Without an exact trusted field
	// or when a permanent mask overlaps, protection falls back to Mask.
	Reference
	// Allow deliberately sends this finding unchanged unless a stricter
	// decision or a declared sensitive field also covers it.
	Allow
)

const (
	// Marker is the default permanent mask. It has no entry in a vault.
	Marker = "[REDACTED]"
	// DefaultTokenPrefix starts a default reversible vault placeholder.
	DefaultTokenPrefix = "[LACUNA_"
	// DefaultTokenSuffix closes a default reversible vault placeholder.
	DefaultTokenSuffix = "]"
)

// MaskEvent describes one permanent replacement emitted by Protect.
// Start and End are half-open UTF-8 byte offsets in the input unit. Index is
// the 0-based permanent replacement count across the Protect call; UnitIndex is
// the 0-based count within Unit. Spans lists every covering model finding in
// start-offset order (empty when a declared Exchange field was missed by the
// model and masked on its own). Field is non-nil only when the replacement
// covers a single exact declared Exchange field (without exposing its value).
// Fallback is true when a finding requested Reference but fell back to Mask.
type MaskEvent struct {
	Unit      int
	Start     int
	End       int
	Index     int
	UnitIndex int
	Spans     []Span
	Field     *FieldRef
	Fallback  bool
}

// Label returns the label of the highest-confidence span in e.Spans, or
// fallback when no model span covered the replacement.
func (e MaskEvent) Label(fallback string) string {
	if len(e.Spans) == 0 {
		return fallback
	}
	best := e.Spans[0]
	for _, s := range e.Spans[1:] {
		if s.Confidence > best.Confidence {
			best = s
		}
	}
	if best.Label == "" {
		return fallback
	}
	return best.Label
}

// MaskFunc formats one permanent replacement string during Protect. Returning ""
// uses Marker. Returning invalid UTF-8, a string containing a NUL byte, or more
// than 256 bytes causes Protect to return ErrInvalid without partial output.
// Implementations shared across concurrent Protect calls should be stateless or
// synchronize their own state.
type MaskFunc func(e MaskEvent) string

// StaticMask returns a MaskFunc that always emits text (or Marker if empty).
func StaticMask(text string) MaskFunc {
	return func(MaskEvent) string { return text }
}

// LabeledMask returns a MaskFunc that emits open + label + close, using the
// highest-confidence covering span's label (or "SECRET" when none exists).
func LabeledMask(open, close string) MaskFunc {
	return func(e MaskEvent) string {
		return open + e.Label("SECRET") + close
	}
}

// NumberedMask returns a stateless MaskFunc that emits open + label + sep + N +
// close, where N is the 1-based replacement index across the Protect call.
func NumberedMask(open, sep, close string) MaskFunc {
	return func(e MaskEvent) string {
		return open + e.Label("SECRET") + sep + strconv.Itoa(e.Index+1) + close
	}
}

// TokenFormat customizes the syntax of reversible vault placeholders issued by
// Protect and the literal mask emitted by Vault.Resolve when a reference is
// denied or repeated. Zero fields select defaults: Prefix "[LACUNA_", Suffix
// "]", and DeniedMask Marker ("[REDACTED]"). When customizing delimiters, set
// both Prefix and Suffix.
type TokenFormat struct {
	Prefix     string
	Suffix     string
	DeniedMask string
}

func (f TokenFormat) normalize() (TokenFormat, error) {
	if (f.Prefix == "") != (f.Suffix == "") {
		return TokenFormat{}, ErrInvalid
	}
	if f.Prefix == "" {
		f.Prefix = DefaultTokenPrefix
		f.Suffix = DefaultTokenSuffix
	}
	if f.DeniedMask == "" {
		f.DeniedMask = Marker
	}
	if !validTokenDelimiter(f.Prefix) || !validTokenDelimiter(f.Suffix) || !validMaskText(f.DeniedMask) {
		return TokenFormat{}, ErrInvalid
	}
	return f, nil
}

func validTokenDelimiter(s string) bool {
	return len(s) > 0 && len(s) <= 64 && utf8.ValidString(s) && !strings.ContainsAny(s, "\x00\r\n")
}

func validMaskText(s string) bool {
	return len(s) > 0 && len(s) <= 256 && utf8.ValidString(s) && strings.IndexByte(s, 0) < 0
}

// Rules controls a single Protect call. The zero value permanently masks all
// located findings with Marker. A positive detection with no range always
// rejects the call.
type Rules struct {
	// Decide receives the input unit index and a finding. It should be a
	// fast local decision. Capture trusted context and policy as needed.
	Decide func(unit int, span Span) Action
	// Mask optionally formats permanent replacements. When nil, Marker is used.
	Mask MaskFunc
	// Exchange is optional. Only trusted application code may supply it.
	Exchange *Exchange
}

// Exchange binds reversible placeholders to a single outgoing attempt.
// Give each attempt its own opaque ID, even across retries or model switches.
// TTL defaults to five minutes and cannot exceed fifteen minutes.
type Exchange struct {
	Attempt string
	Fields  []Field
	TTL     time.Duration
	Format  TokenFormat
}

// Field describes a sensitive field from a trusted source adapter. Start and End
// are half-open UTF-8 byte offsets in the unit. Source must identify the exact
// field, Version its immutable revision. Use opaque IDs, never secret text.
// Value must match the bytes at the given location. One field revision has
// exactly one value. A declared field stays masked even if the model misses
// it. Supply neither model output nor a detector's guesses as proof of origin.
type Field struct {
	Unit, Start, End int
	Source, Version  string
	Value            string `json:"-"`
}

// String omits the original field value.
func (Field) String() string { return Marker }

// GoString omits the original field value.
func (Field) GoString() string { return Marker }

// Reason is a set of reasons an entire request was rejected.
type Reason uint8

const (
	// PolicyDenied means the application rejected a located finding.
	PolicyDenied Reason = 1 << iota
	// MissingRange means a positive detection lacked a reliable location.
	MissingRange
)

// Rejected describes an atomic content refusal. Units contains at most 64
// distinct input indices. If Complete is false, more units were affected.
// Reason may combine PolicyDenied and MissingRange.
type Rejected struct {
	Units    []int
	Reason   Reason
	Complete bool
}

// Error never includes input text or model evidence.
func (*Rejected) Error() string { return "lacuna: content rejected" }

func (r *Rejected) add(unit int, reason Reason) {
	r.Reason |= reason
	if len(r.Units) < 64 {
		r.Units = append(r.Units, unit)
	} else {
		r.Complete = false
	}
}

func validID(s string) bool {
	return len(s) > 0 && len(s) <= 256 && utf8.ValidString(s) && !strings.ContainsAny(s, "\x00\r\n")
}

func validRange(text string, start, end int) bool {
	return start >= 0 && start < end && end <= len(text) &&
		utf8.RuneStart(text[start]) && (end == len(text) || utf8.RuneStart(text[end]))
}

// Freeze the grants before invoking any application callback.
func (e *Exchange) bind(units []Unit) (Exchange, error) {
	if e == nil {
		return Exchange{}, nil
	}
	if len(e.Fields) > 256 {
		return Exchange{}, ErrLimit
	}
	if !validID(e.Attempt) || len(e.Fields) == 0 || e.TTL < 0 || e.TTL > 15*time.Minute {
		return Exchange{}, ErrInvalid
	}
	bound := *e
	if bound.TTL == 0 {
		bound.TTL = 5 * time.Minute
	}
	format, err := bound.Format.normalize()
	if err != nil {
		return Exchange{}, err
	}
	bound.Format = format
	bound.Fields = slices.Clone(e.Fields)
	slices.SortFunc(bound.Fields, func(a, b Field) int {
		if a.Unit != b.Unit {
			return cmp.Compare(a.Unit, b.Unit)
		}
		return cmp.Compare(a.Start, b.Start)
	})
	remaining := 64 << 10
	type revision struct{ source, version string }
	values := make(map[revision]string, len(bound.Fields))
	for i, f := range bound.Fields {
		if f.Unit < 0 || f.Unit >= len(units) || !validID(f.Source) || !validID(f.Version) {
			return Exchange{}, ErrInvalid
		}
		if len(f.Value) > remaining {
			return Exchange{}, ErrLimit
		}
		remaining -= len(f.Value)
		text := units[f.Unit].Text
		if !validRange(text, f.Start, f.End) || text[f.Start:f.End] != f.Value {
			return Exchange{}, ErrInvalid
		}
		if i > 0 && bound.Fields[i-1].Unit == f.Unit && bound.Fields[i-1].End > f.Start {
			return Exchange{}, ErrInvalid
		}
		key := revision{f.Source, f.Version}
		if old, ok := values[key]; ok && old != f.Value {
			return Exchange{}, ErrInvalid
		}
		values[key] = f.Value
	}
	return bound, nil
}
