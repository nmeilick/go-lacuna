package detect_test

import (
	"bufio"
	"context"
	"encoding/json"
	"maps"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/nmeilick/go-lacuna"
)

// TestReference compares complete public results with independently captured
// v1.4.0 output. Neither weights nor application inputs ship in this module.
func TestReference(t *testing.T) {
	dir, path := os.Getenv("LACUNA_MODEL_DIR"), os.Getenv("LACUNA_REFERENCE")
	if dir == "" || path == "" {
		t.Skip("set LACUNA_MODEL_DIR and LACUNA_REFERENCE to run the v10 comparison")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 8*time.Minute)
	defer cancel()
	engine, err := lacuna.Open(ctx, lacuna.Bundle{Dir: dir}, lacuna.Limits{Timeout: 4 * time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := engine.Close(ctx); err != nil {
			t.Error(err)
		}
	}()
	scope, err := engine.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	defer scope.Close()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	type finding struct {
		Label      string
		Start, End int
	}
	sc := bufio.NewScanner(f)
	line := 0
	for sc.Scan() {
		line++
		var sample struct {
			Text, Action string
			Ranges       []finding
		}
		if err := json.Unmarshal(sc.Bytes(), &sample); err != nil {
			t.Fatalf("case %d: invalid reference row", line)
		}
		ev, err := scope.Analyze(ctx, []lacuna.Unit{{Text: sample.Text}})
		if err != nil {
			t.Fatalf("case %d: %v", line, err)
		}
		got := ev[0]
		wantWarning := sample.Action == "redact" && len(sample.Ranges) == 0
		if sample.Action != "allow" && sample.Action != "redact" || sample.Action == "allow" && len(sample.Ranges) != 0 {
			t.Fatalf("case %d: invalid reference decision", line)
		}
		offsets := make([]int, 0, len(sample.Text)+1)
		for off := range sample.Text {
			offsets = append(offsets, off)
		}
		offsets = append(offsets, len(sample.Text))
		expected := make(map[finding]bool)
		for _, want := range sample.Ranges {
			if want.Start < 0 || want.Start >= want.End || want.End >= len(offsets) {
				t.Fatalf("case %d: invalid reference interval", line)
			}
			expected[finding{want.Label, offsets[want.Start], offsets[want.End]}] = true
		}
		// Overlapping windows may report the same interval at different
		// confidence levels. The reference reports only labels and ranges.
		actual := make(map[finding]bool)
		for _, s := range got.Spans {
			actual[finding{s.Label, s.Start, s.End}] = true
		}
		if got.Unlocated != wantWarning || !maps.Equal(actual, expected) {
			t.Errorf("case %d: got %v and warning %t, want %v and %t", line, actual, got.Unlocated, expected, wantWarning)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if line == 0 {
		t.Fatal("no reference cases")
	}
	t.Logf("%d v10 reference cases, %d model evaluations", line, engine.Stats().Inferences)
}

// These v10 predictions cut through the first or last UTF-8 character of
// the password. Masking must include every character touched by the model.
func TestMaskWholeCharacters(t *testing.T) {
	dir := os.Getenv("LACUNA_MODEL_DIR")
	if dir == "" {
		t.Skip("set LACUNA_MODEL_DIR to check v10 character boundaries")
	}
	ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
	defer cancel()
	engine, err := lacuna.Open(ctx, lacuna.Bundle{Dir: dir}, lacuna.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := engine.Close(ctx); err != nil {
			t.Error(err)
		}
	}()
	scope, err := engine.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	defer scope.Close()
	out, err := scope.Protect(ctx, []lacuna.Unit{
		{Text: "Password: SilverTulip!734€."},
		{Text: "Das Passwort lautet 👁️‍🗨️SilverTulip!734."},
	}, lacuna.Rules{})
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	want := []string{"Password: " + lacuna.Marker + ".", "Das Passwort lautet " + lacuna.Marker + "."}
	if !slices.Equal(out.Texts(), want) {
		t.Fatal("masking did not cover whole characters")
	}
}
