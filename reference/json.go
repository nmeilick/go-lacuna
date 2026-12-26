package reference

import (
	"encoding/base64"
	"encoding/json"
	"strings"
	"unicode/utf8"
)

// Range selects [Start, End) bytes of one input.
type Range struct {
	Start int `json:"s"`
	End   int `json:"e"`
}

// Binding locates one exact replacement in the submitter's original JSON.
// Strings selects successive quoted literals, each within the decoded bytes
// of the previous string. A binary attachment has a base64 payload following
// PrefixBytes bytes of the last string. Removed refers to the decoded text.
// Path may identify the outer field to a trusted caller. It must not include
// user data. Never forward a binding to the model.
type Binding struct {
	Marker      string  `json:"m"`
	Path        string  `json:"p,omitempty"`
	Strings     []Range `json:"j"`
	Base64      bool    `json:"b,omitempty"`
	PrefixBytes int     `json:"x,omitempty"`
	Removed     Range   `json:"r"`
}

// MaxHeader bounds private exchange metadata before a request is sent.
const MaxHeader = 24 << 10

// Encode returns a bounded private response header. It contains locations only.
func Encode(bindings []Binding) (string, error) {
	if len(bindings) == 0 {
		return "", nil
	}
	if len(bindings) > 256 {
		return "", ErrReference
	}
	b, err := json.Marshal(bindings)
	if err != nil || base64.RawStdEncoding.EncodedLen(len(b)) > MaxHeader {
		return "", ErrReference
	}
	return base64.RawStdEncoding.EncodeToString(b), nil
}

// Decode reads a trusted submitter-only header using DefaultScheme. Bindings
// must still be checked against the same submission, never a later request or
// an upstream header.
func Decode(header string) ([]Binding, error) {
	return defaultScheme.Decode(header)
}

// Decode reads a trusted submitter-only header and validates every marker
// against s. Bindings must still be checked against the same submission.
func (s *Scheme) Decode(header string) ([]Binding, error) {
	if s == nil {
		return nil, ErrReference
	}
	if header == "" {
		return nil, nil
	}
	if len(header) > MaxHeader {
		return nil, ErrReference
	}
	data, err := base64.RawStdEncoding.DecodeString(header)
	if err != nil {
		return nil, ErrReference
	}
	var bs []Binding
	if json.Unmarshal(data, &bs) != nil || len(bs) == 0 || len(bs) > 256 {
		return nil, ErrReference
	}
	seen := make(map[string]bool, len(bs))
	for _, b := range bs {
		if !s.Valid(b.Marker) || seen[b.Marker] || len(b.Strings) == 0 || len(b.Strings) > 4 {
			return nil, ErrReference
		}
		seen[b.Marker] = true
	}
	return bs, nil
}

// Original reads the exact removed value from a trusted source document,
// validating b.Marker against DefaultScheme.
func (b Binding) Original(input []byte) (string, error) {
	return defaultScheme.Original(b, input)
}

// Original reads the exact removed value from a trusted source document,
// validating b.Marker against s. The caller owns authorization. Limit
// cumulative work across the whole exchange.
func (s *Scheme) Original(b Binding, input []byte) (string, error) {
	if s == nil || len(b.Strings) == 0 || len(b.Strings) > 4 || !s.Valid(b.Marker) {
		return "", ErrReference
	}
	var text string
	for _, r := range b.Strings {
		if r.Start < 0 || r.End <= r.Start || r.End > len(input) || input[r.Start] != '"' || json.Unmarshal(input[r.Start:r.End], &text) != nil {
			return "", ErrReference
		}
		input = []byte(text)
	}
	if b.Base64 {
		if b.PrefixBytes < 0 || b.PrefixBytes > len(text) {
			return "", ErrReference
		}
		payload := strings.Map(func(r rune) rune {
			switch r {
			case ' ', '\r', '\n', '\t':
				return -1
			}
			return r
		}, text[b.PrefixBytes:])
		var err error
		for _, enc := range []*base64.Encoding{base64.StdEncoding, base64.RawStdEncoding, base64.URLEncoding, base64.RawURLEncoding} {
			input, err = enc.DecodeString(payload)
			if err == nil {
				break
			}
		}
		if err != nil {
			return "", ErrReference
		}
	} else if b.PrefixBytes != 0 {
		return "", ErrReference
	}
	r := b.Removed
	if r.Start < 0 || r.End <= r.Start || r.End > len(input) || !utf8.Valid(input[r.Start:r.End]) {
		return "", ErrReference
	}
	return string(input[r.Start:r.End]), nil
}

// OuterRange projects the removed range onto the caller's decoded outer text,
// validating b.Marker against DefaultScheme.
func (b Binding) OuterRange(outer string) (Range, bool) {
	return defaultScheme.OuterRange(b, outer)
}

// OuterRange projects the removed range onto the caller's decoded outer text,
// preserving the original spelling of escapes inside nested JSON and validating
// b.Marker against s. Binary attachments have no such range. The caller must
// check the outer field first.
func (s *Scheme) OuterRange(b Binding, outer string) (Range, bool) {
	if s == nil || b.Base64 || b.PrefixBytes != 0 || len(b.Strings) == 0 || len(b.Strings) > 4 || !s.Valid(b.Marker) {
		return Range{}, false
	}
	return project(outer, b.Strings[1:], b.Removed)
}

func project(s string, layers []Range, removed Range) (Range, bool) {
	if len(layers) == 0 {
		if removed.Start < 0 || removed.End <= removed.Start || removed.End > len(s) || !utf8.ValidString(s[removed.Start:removed.End]) {
			return Range{}, false
		}
		return removed, true
	}
	r := layers[0]
	if r.Start < 0 || r.End <= r.Start || r.End > len(s) || !utf8.ValidString(s[r.Start:r.End]) || s[r.Start] != '"' || s[r.End-1] != '"' {
		return Range{}, false
	}
	var decoded string
	if json.Unmarshal([]byte(s[r.Start:r.End]), &decoded) != nil {
		return Range{}, false
	}
	loc, ok := project(decoded, layers[1:], removed)
	if !ok {
		return Range{}, false
	}
	p := projection{pos: 1, decoded: decoded, quoted: s[r.Start:r.End]}
	v, ok := p.next(loc)
	return Range{v.Start + r.Start, v.End + r.Start}, ok
}

// ProjectJSON maps sorted, disjoint byte ranges from a decoded JSON string
// to the corresponding escaped ranges, including the leading quote in the
// coordinate system. It decodes the literal only once for all occurrences.
func ProjectJSON(quoted []byte, ranges []Range) ([]Range, error) {
	if len(quoted) < 2 || quoted[0] != '"' || quoted[len(quoted)-1] != '"' || !utf8.Valid(quoted) {
		return nil, ErrReference
	}
	var decoded string
	if json.Unmarshal(quoted, &decoded) != nil {
		return nil, ErrReference
	}
	p := projection{pos: 1, decoded: decoded, quoted: string(quoted)}
	out := make([]Range, 0, len(ranges))
	for _, r := range ranges {
		v, ok := p.next(r)
		if !ok {
			return nil, ErrReference
		}
		out = append(out, v)
	}
	return out, nil
}

type projection struct {
	quoted, decoded string
	pos, offset     int
}

func (p *projection) next(loc Range) (Range, bool) {
	if loc.Start < p.offset || loc.End <= loc.Start || loc.End > len(p.decoded) || !utf8.ValidString(p.decoded[loc.Start:loc.End]) {
		return Range{}, false
	}
	// A supplementary code point escaped with \u occupies two surrogate escapes.
	var out Range
	for p.offset < loc.End {
		if p.offset == loc.Start {
			out.Start = p.pos
		}
		_, n := utf8.DecodeRuneInString(p.decoded[p.offset:])
		if p.quoted[p.pos] != '\\' {
			p.pos += n
		} else if p.quoted[p.pos+1] != 'u' {
			p.pos += 2
		} else if n == 4 {
			p.pos += 12
		} else {
			p.pos += 6
		}
		p.offset += n
	}
	out.End = p.pos
	return out, out.Start > 0 && out.End < len(p.quoted)
}
