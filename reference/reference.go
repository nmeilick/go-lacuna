// Package reference names exact replacements for callers combining Lacuna
// evidence with other detectors. A name is never permission to reveal a value.
//
// Token syntax is configurable via Scheme and Config. Package-level functions
// operate on DefaultScheme ("«ref:<32-hex>»", refusing "«redacted").
package reference

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"slices"
	"strings"
	"unicode/utf8"
)

// ErrReference indicates an unknown, damaged, denied, invalid or over-budget replacement.
var ErrReference = errors.New("reference: cannot restore the complete text")

// Config defines the token syntax for a Scheme.
//
// Valid tokens have the exact form:
//
//	Open + Tag + ":" + <32 lowercase hex characters> + Close
//
// When Open and Close are both empty, they default to "«" and "»". Setting only
// one delimiter returns ErrReference. An empty Tag defaults to "ref".
// RefuseTags lists additional tag names (for example a permanent mask tag such
// as "redacted") that Contains and Restore refuse when prefixed by Open or,
// when damaged without Open, followed by ":" and 8 hex characters.
type Config struct {
	Open       string
	Tag        string
	Close      string
	RefuseTags []string
}

// DefaultConfig returns the neutral default reference syntax ("«ref:<32-hex>»",
// refusing permanent masks tagged "redacted").
func DefaultConfig() Config {
	return Config{
		Open:       "«",
		Tag:        "ref",
		Close:      "»",
		RefuseTags: []string{"redacted"},
	}
}

// Scheme defines an immutable token syntax for issuing, validating, decoding,
// and restoring exact opaque references.
type Scheme struct {
	open         string
	tag          string
	close        string
	prefix       string
	size         int
	openPrefixes []string
	bareTags     []string
}

var defaultScheme = mustScheme(DefaultConfig())

func mustScheme(cfg Config) *Scheme {
	s, err := NewScheme(cfg)
	if err != nil {
		panic(err)
	}
	return s
}

// DefaultScheme returns the default reference scheme ("«ref:<32-hex>»").
func DefaultScheme() *Scheme { return defaultScheme }

// NewScheme validates cfg and constructs an immutable Scheme.
func NewScheme(cfg Config) (*Scheme, error) {
	if (cfg.Open == "") != (cfg.Close == "") {
		return nil, ErrReference
	}
	if cfg.Open == "" {
		cfg.Open = "«"
		cfg.Close = "»"
	}
	if cfg.Tag == "" {
		cfg.Tag = "ref"
	}
	if !validDelimiter(cfg.Open) || !validDelimiter(cfg.Close) || !validTag(cfg.Tag) {
		return nil, ErrReference
	}
	openPrefixes := make([]string, 0, 1+len(cfg.RefuseTags))
	bareTags := make([]string, 0, 1+len(cfg.RefuseTags))
	openPrefixes = append(openPrefixes, cfg.Open+cfg.Tag)
	bareTags = append(bareTags, cfg.Tag)
	for _, rt := range cfg.RefuseTags {
		if !validTag(rt) || slices.Contains(bareTags, rt) {
			return nil, ErrReference
		}
		openPrefixes = append(openPrefixes, cfg.Open+rt)
		bareTags = append(bareTags, rt)
	}
	prefix := cfg.Open + cfg.Tag + ":"
	return &Scheme{
		open:         cfg.Open,
		tag:          cfg.Tag,
		close:        cfg.Close,
		prefix:       prefix,
		size:         len(prefix) + 32 + len(cfg.Close),
		openPrefixes: openPrefixes,
		bareTags:     bareTags,
	}, nil
}

func validDelimiter(s string) bool {
	return len(s) > 0 && len(s) <= 64 && utf8.ValidString(s) && !strings.ContainsAny(s, "\x00\r\n \t")
}

func validTag(s string) bool {
	return len(s) > 0 && len(s) <= 64 && utf8.ValidString(s) && !strings.ContainsAny(s, ":\x00\r\n \t")
}

func isWordByte(b byte) bool {
	return (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z')
}

// Open returns the opening delimiter before the tag (for example "«").
func (s *Scheme) Open() string { return s.open }

// Tag returns the configured token tag before ":" (for example "ref").
func (s *Scheme) Tag() string { return s.tag }

// Prefix returns the exact opening prefix before the 32-character hex ID.
func (s *Scheme) Prefix() string { return s.prefix }

// Suffix returns the closing delimiter after the 32-character hex ID.
func (s *Scheme) Suffix() string { return s.close }

// Size returns the complete token length in bytes.
func (s *Scheme) Size() int { return s.size }

// Contains reports a reference, a damaged reference prefix, or a refused mask
// under s. An unsupported destination must refuse these before writing.
func (s *Scheme) Contains(text string) bool {
	if s == nil {
		return false
	}
	for _, p := range s.openPrefixes {
		if strings.Contains(text, p) {
			return true
		}
	}
	// A missing opening delimiter is still recognizable by "<tag>:<8-hex>"
	// starting at a non-alphanumeric boundary.
	for _, tag := range s.bareTags {
		needle := tag + ":"
		rest := text
		offset := 0
		for {
			i := strings.Index(rest, needle)
			if i < 0 {
				break
			}
			abs := offset + i
			if abs == 0 || !isWordByte(text[abs-1]) {
				tail := rest[i+len(needle):]
				if len(tail) >= 8 {
					if _, err := hex.DecodeString(tail[:8]); err == nil {
						return true
					}
				}
			}
			step := i + len(needle)
			offset += step
			rest = rest[step:]
		}
	}
	return false
}

// Valid checks the exact token syntax for s, not membership in an exchange.
func (s *Scheme) Valid(token string) bool {
	if s == nil || len(token) != s.size || !strings.HasPrefix(token, s.prefix) || !strings.HasSuffix(token, s.close) {
		return false
	}
	for _, b := range token[len(s.prefix) : len(s.prefix)+32] {
		if !(b >= '0' && b <= '9' || b >= 'a' && b <= 'f') {
			return false
		}
	}
	return true
}

func (s *Scheme) hasOpenPrefix(text string) bool {
	for _, p := range s.openPrefixes {
		if strings.HasPrefix(text, p) {
			return true
		}
	}
	return false
}

// Issuer gives unchanged source occurrences stable opaque names for its lifetime.
// Keep one per application instance. It retains no inputs or mapping tables.
type Issuer struct {
	scheme *Scheme
	key    [32]byte
	ready  bool
}

// NewIssuer creates an independent namespace using s.
func (s *Scheme) NewIssuer() *Issuer {
	if s == nil {
		s = defaultScheme
	}
	i := &Issuer{scheme: s, ready: true}
	rand.Read(i.key[:])
	return i
}

// Scheme returns the token scheme used by this issuer.
func (i *Issuer) Scheme() *Scheme {
	if i == nil || i.scheme == nil {
		return defaultScheme
	}
	return i.scheme
}

// Name binds a token to the caller's private scope, unique occurrence and exact
// removed bytes. Use an unambiguous source identity that includes its revision.
func (i *Issuer) Name(scope, occurrence, removed []byte) (string, error) {
	if i == nil || !i.ready || i.scheme == nil || len(scope) == 0 || len(occurrence) == 0 || len(removed) == 0 {
		return "", ErrReference
	}
	h := hmac.New(sha256.New, i.key[:])
	var size [8]byte
	for _, p := range [][]byte{scope, occurrence, removed} {
		binary.BigEndian.PutUint64(size[:], uint64(len(p)))
		h.Write(size[:])
		h.Write(p)
	}
	return i.scheme.prefix + hex.EncodeToString(h.Sum(nil)[:16]) + i.scheme.close, nil
}

// Restore resolves every occurrence under s in one decoded string, including
// repetitions. Supply a lookup confined to the winning request and intended
// destination. Returned bytes are never interpreted as further references. On
// failure no partial result is returned. Never use as a filter over a stream or
// command.
func (s *Scheme) Restore(text string, maxBytes int, lookup func(string) (string, bool)) (string, error) {
	if s == nil || maxBytes < 0 || !utf8.ValidString(text) {
		return "", ErrReference
	}
	if !s.Contains(text) {
		if len(text) > maxBytes {
			return "", ErrReference
		}
		return text, nil
	}
	var b strings.Builder
	for {
		at := strings.Index(text, s.open)
		if at < 0 {
			break
		}
		if at > maxBytes-b.Len() || s.Contains(text[:at]) {
			return "", ErrReference
		}
		b.WriteString(text[:at])
		text = text[at:]
		if !s.hasOpenPrefix(text) {
			_, n := utf8.DecodeRuneInString(text)
			if n > maxBytes-b.Len() {
				return "", ErrReference
			}
			b.WriteString(text[:n])
			text = text[n:]
			continue
		}
		if len(text) < s.size || !s.Valid(text[:s.size]) || lookup == nil {
			return "", ErrReference
		}
		v, ok := lookup(text[:s.size])
		if !ok || v == "" || len(v) > maxBytes-b.Len() || !utf8.ValidString(v) {
			return "", ErrReference
		}
		b.WriteString(v)
		text = text[s.size:]
	}
	if len(text) > maxBytes-b.Len() || s.Contains(text) {
		return "", ErrReference
	}
	b.WriteString(text)
	return b.String(), nil
}

// Convenience helpers bound to DefaultScheme().

// Contains reports a reference, damaged prefix, or refused mask under DefaultScheme.
func Contains(s string) bool { return defaultScheme.Contains(s) }

// Valid checks the exact token syntax under DefaultScheme.
func Valid(s string) bool { return defaultScheme.Valid(s) }

// NewIssuer creates an independent namespace using DefaultScheme.
func NewIssuer() *Issuer { return defaultScheme.NewIssuer() }

// Restore resolves every reference under DefaultScheme in one decoded string.
func Restore(text string, maxBytes int, lookup func(string) (string, bool)) (string, error) {
	return defaultScheme.Restore(text, maxBytes, lookup)
}
