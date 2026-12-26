package detect_test

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/nmeilick/go-lacuna/internal/detect"
)

// The callback owns cached window evidence. Exercise Analyze against the same
// slices twice so rebasing an offset in place would corrupt the second result.
func TestWindowEvidence(t *testing.T) {
	dir := os.Getenv("LACUNA_MODEL_DIR")
	if dir == "" {
		t.Skip("set LACUNA_MODEL_DIR to check v10 window planning")
	}
	read := func(name string) []byte {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	d, err := detect.Open(read("tokenizer.json"), read("crf_params.json"))
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat(" ", 600) + "πABCD" + strings.Repeat(" ", 700)
	first := detect.Span{Start: 602, End: 605, Label: "CLOUD_KEY", Confidence: 0.98}
	last := detect.Span{Start: 103, End: 106, Label: "CLOUD_KEY", Confidence: 0.96}
	other := detect.Span{Start: 102, End: 104, Label: "AI_API_KEY", Confidence: 0.99}
	cache := map[string]detect.Evidence{
		text[:651]:     {Spans: []detect.Span{first}},
		text[500:1151]: {Spans: []detect.Span{last, other}},
		text[1001:]:    {Unlocated: true},
	}
	lookup := func(_ context.Context, s string) (detect.Evidence, error) {
		ev, ok := cache[s]
		if !ok {
			t.Fatal("unexpected window")
		}
		return ev, nil
	}
	want := []detect.Span{other, first, last}
	want[0].Start += 500
	want[0].End += 500
	want[2].Start += 500
	want[2].End += 500
	for range 2 {
		got, err := d.Analyze(t.Context(), text, "", lookup)
		if err != nil || !got.Unlocated || !slices.Equal(got.Spans, want) {
			t.Fatalf("lost warning or coverage from overlapping windows: %+v, %v", got, err)
		}
	}

	// A matching context prefix requires a bare body scan. Ignore only the
	// prefix itself, retaining warnings and body evidence from both windows.
	cache["hint\nπABCD"] = detect.Evidence{Spans: []detect.Span{{Start: 0, End: 4, Label: "CLOUD_KEY", Confidence: 1}}}
	cache["πABCD"] = detect.Evidence{Unlocated: true}
	bare, err := d.Analyze(t.Context(), "πABCD", "  hint \nignored", lookup)
	if err != nil || !bare.Unlocated || len(bare.Spans) != 0 {
		t.Fatalf("unsafe prefix handling: %+v, %v", bare, err)
	}

	// Four-byte fallback can put 650 runes beyond the 2048-token graph.
	// The final character must be covered by an intact, rebased window.
	text = strings.Repeat("\U0010ffff", 700) + "Z"
	got, err := d.Analyze(t.Context(), text, "", func(_ context.Context, s string) (detect.Evidence, error) {
		if !utf8.ValidString(s) || len(s)+3 > 2048 {
			t.Fatal("invalid or oversized fallback window")
		}
		if strings.HasSuffix(s, "Z") {
			return detect.Evidence{Spans: []detect.Span{{Start: len(s) - 1, End: len(s), Label: "CLOUD_KEY", Confidence: 1}}}, nil
		}
		return detect.Evidence{}, nil
	})
	if err != nil || len(got.Spans) != 1 || got.Spans[0].Start != len(text)-1 || got.Spans[0].End != len(text) {
		t.Fatalf("uncovered tail: %+v, %v", got, err)
	}
}
