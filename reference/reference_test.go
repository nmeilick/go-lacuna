package reference_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/nmeilick/go-lacuna/reference"
)

func TestExchange(t *testing.T) {
	i := reference.NewIssuer()
	name := func(scope, position string) string {
		m, err := i.Name([]byte(scope), []byte(position), []byte("synthetic"))
		if err != nil || !reference.Valid(m) {
			t.Fatal(err)
		}
		return m
	}
	a, b := name("chat", "1"), name("chat", "2")
	if a != name("chat", "1") || a == b || a == name("other", "1") {
		t.Fatal("unstable or shared references")
	}
	lookup := func(m string) (string, bool) { return b, m == a }
	if v, err := reference.Restore(a+a, 2*len(b), lookup); err != nil || v != b+b {
		t.Fatal("lookups must be single pass and repeatable")
	}
	if v, err := reference.Restore("«bonjour» "+a, 128, lookup); err != nil || v != "«bonjour» "+b {
		t.Fatalf("ordinary guillemets rejected: %q, %v", v, err)
	}
	for _, s := range []string{a + b, a + a, a + "«redacted»", a[:len(a)-1], strings.TrimPrefix(a, "«")} {
		if v, err := reference.Restore(s, len(b), lookup); err == nil || v != "" {
			t.Fatalf("partial expansion accepted for %q", s)
		}
	}
}

func TestCustomScheme(t *testing.T) {
	scheme, err := reference.NewScheme(reference.Config{
		Open:       "[",
		Tag:        "app-ref",
		Close:      "]",
		RefuseTags: []string{"app-redacted"},
	})
	if err != nil {
		t.Fatal(err)
	}
	issuer := scheme.NewIssuer()
	tok, err := issuer.Name([]byte("sess"), []byte("field#1"), []byte("secret-val"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(tok, "[app-ref:") || !strings.HasSuffix(tok, "]") || !scheme.Valid(tok) {
		t.Fatalf("unexpected custom token %q", tok)
	}
	if reference.Valid(tok) {
		t.Fatal("custom token validated under default scheme")
	}
	lookup := func(m string) (string, bool) { return "secret-val", m == tok }
	got, err := scheme.Restore("value="+tok+" [note]", 64, lookup)
	if err != nil || got != "value=secret-val [note]" {
		t.Fatalf("custom restore got %q, %v", got, err)
	}
	for _, bad := range []string{
		tok + "[app-redacted:deadbeef]",
		strings.TrimPrefix(tok, "["),
		"prefix app-redacted:01234567",
	} {
		if !scheme.Contains(bad) {
			t.Fatalf("scheme.Contains missed %q", bad)
		}
		if _, err := scheme.Restore(bad, 128, lookup); err == nil {
			t.Fatalf("scheme.Restore accepted %q", bad)
		}
	}
	if scheme.Contains("myapp-ref:01234567") || scheme.Contains("app-ref: main") {
		t.Fatal("ordinary text triggered false positive")
	}

	raw, _ := json.Marshal(`{"k":"secret-val"}`)
	b := reference.Binding{Marker: tok, Strings: []reference.Range{{Start: 0, End: len(raw)}, {Start: 5, End: 17}}, Removed: reference.Range{Start: 0, End: 10}}
	header, err := reference.Encode([]reference.Binding{b})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := reference.Decode(header); err == nil {
		t.Fatal("default scheme decoded custom scheme header")
	}
	bs, err := scheme.Decode(header)
	if err != nil || len(bs) != 1 {
		t.Fatalf("scheme.Decode failed: %v", err)
	}
	if v, err := scheme.Original(bs[0], raw); err != nil || v != "secret-val" {
		t.Fatalf("scheme.Original got %q, %v", v, err)
	}

	// Self-overlapping Open delimiters ("{{", "aba") must neither bypass refusal
	// nor falsely reject valid tokens preceded by an extra delimiter byte.
	braceScheme, err := reference.NewScheme(reference.Config{
		Open:       "{{",
		Tag:        "ref",
		Close:      "}}",
		RefuseTags: []string{"redacted"},
	})
	if err != nil {
		t.Fatal(err)
	}
	braceTok, err := braceScheme.NewIssuer().Name([]byte("s"), []byte("1"), []byte("val"))
	if err != nil {
		t.Fatal(err)
	}
	braceLookup := func(m string) (string, bool) { return "val", m == braceTok }
	if v, err := braceScheme.Restore("{"+braceTok+"}", 64, braceLookup); err != nil || v != "{val}" {
		t.Fatalf("self-overlapping Open restore got %q, %v", v, err)
	}
	for _, bad := range []string{"{{{redacted}}}", "{{{ref:1234}}}"} {
		if _, err := braceScheme.Restore(bad, 64, braceLookup); err == nil {
			t.Fatalf("self-overlapping Open failed to reject %q", bad)
		}
	}
	abaScheme, err := reference.NewScheme(reference.Config{Open: "aba", Tag: "ref", Close: "aba"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := abaScheme.Restore("ababaref:01234567", 64, braceLookup); err == nil {
		t.Fatal("self-overlapping word Open failed to reject damaged prefix")
	}

	// Reject mismatched delimiters, whitespace, colons in tags, and duplicate refuse tags.
	for _, badCfg := range []reference.Config{
		{Open: "["},
		{Close: "]"},
		{Open: "[", Close: "]", Tag: "bad:tag"},
		{Open: "[", Close: "]", Tag: "bad tag"},
		{Open: "[", Close: "]", Tag: "ok", RefuseTags: []string{"ok"}},
		{Open: "[", Close: "]", Tag: "ok", RefuseTags: []string{""}},
	} {
		if _, err := reference.NewScheme(badCfg); err == nil {
			t.Fatalf("accepted invalid config %+v", badCfg)
		}
	}
}

func TestLocations(t *testing.T) {
	marker, err := reference.NewIssuer().Name([]byte("chat"), []byte("field"), []byte("data"))
	if err != nil {
		t.Fatal(err)
	}
	const inner = `{"key":"a\n\ud83d\ude00\u03c0\/"}`
	raw, err := json.Marshal(inner)
	if err != nil {
		t.Fatal(err)
	}
	b := reference.Binding{Marker: marker, Strings: []reference.Range{{Start: 0, End: len(raw)}, {Start: 7, End: len(inner) - 1}}, Removed: reference.Range{Start: 2, End: 8}}
	header, err := reference.Encode([]reference.Binding{b})
	if err != nil {
		t.Fatal(err)
	}
	bs, err := reference.Decode(header)
	if err != nil || len(bs) != 1 {
		t.Fatal(err)
	}
	if v, err := bs[0].Original(raw); err != nil || v != "😀π" {
		t.Fatal("incorrect decoded location")
	}
	if r, ok := bs[0].OuterRange(inner); !ok || inner[r.Start:r.End] != `\ud83d\ude00\u03c0` {
		t.Fatal("incorrect escape spelling")
	}
	b.Removed.Start++
	if _, ok := b.OuterRange(inner); ok {
		t.Fatal("split code point")
	}
	b.Base64 = true
	b.Strings = []reference.Range{{Start: 0, End: 10}}
	b.PrefixBytes = 4
	b.Removed = reference.Range{Start: 0, End: 3}
	if v, err := b.Original([]byte(`"url:YWJj"`)); err != nil || v != "abc" {
		t.Fatal("incorrect binary location")
	}
	if _, err := b.Original(nil); err == nil {
		t.Fatal("invalid range")
	}
}

func TestProjection(t *testing.T) {
	if reference.Contains("config-ref: main") || reference.Contains("pref:01234567") {
		t.Fatal("ordinary configuration key")
	}
	const raw = `"a\n\u00dfz"`
	locs, err := reference.ProjectJSON([]byte(raw), []reference.Range{{Start: 0, End: 1}, {Start: 2, End: 4}, {Start: 4, End: 5}})
	if err != nil || len(locs) != 3 || raw[locs[1].Start:locs[1].End] != `\u00df` || raw[locs[2].Start:locs[2].End] != "z" {
		t.Fatal("multiple replacements")
	}
}
