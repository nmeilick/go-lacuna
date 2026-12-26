package lacuna_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	lacuna "github.com/nmeilick/go-lacuna"
)

func ExampleScope_Protect() {
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	engine, err := lacuna.Open(ctx, lacuna.Bundle{Dir: os.Getenv("LACUNA_MODEL_DIR")}, lacuna.Limits{})
	if err != nil {
		return
	}
	defer engine.Close(ctx)
	scope, err := engine.NewScope()
	if err != nil {
		return
	}
	defer scope.Close()

	in := []lacuna.Unit{{Text: "Review this ticket."}}
	out, err := scope.Protect(ctx, in, lacuna.Rules{
		Decide: func(_ int, finding lacuna.Span) lacuna.Action {
			if finding.Label == "PRIVATE_KEY_MATERIAL" {
				return lacuna.Reject
			}
			return lacuna.Mask
		},
	})
	var refusal *lacuna.Rejected
	if errors.As(err, &refusal) {
		fmt.Println("Withheld input units", refusal.Units)
		return
	}
	if err != nil {
		return
	}
	defer out.Close()
	_ = out.Texts() // Send only this projection to the provider.
}

func TestProtectExchange(t *testing.T) {
	dir := os.Getenv("LACUNA_MODEL_DIR")
	if dir == "" {
		t.Skip("set LACUNA_MODEL_DIR to the v10 model bundle")
	}
	ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
	defer cancel()
	engine, err := lacuna.Open(ctx, lacuna.Bundle{Dir: dir}, lacuna.Limits{Queue: 1})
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
	const prefix = "Das vorläufige Passwort für den Datenbankserver ist "
	const value = "Sommerregen42!"
	u := lacuna.Unit{Text: prefix + value}
	in := []lacuna.Unit{u, u, u}
	out, err := scope.Protect(ctx, in, lacuna.Rules{})
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if out.Vault() != nil || out.Texts()[0] != prefix+lacuna.Marker {
		t.Fatal("default masking retained a reversible reference or missed the password")
	}
	reject := lacuna.Rules{Decide: func(int, lacuna.Span) lacuna.Action { return lacuna.Reject }}
	out, err = scope.Protect(ctx, in, reject)
	var refusal *lacuna.Rejected
	if out != nil || !errors.As(err, &refusal) || !refusal.Complete || refusal.Reason != lacuna.PolicyDenied ||
		!slices.Equal(refusal.Units, []int{0, 1, 2}) || strings.Contains(err.Error(), value) {
		t.Fatal("rejection did not atomically account for all occurrences")
	}

	f := lacuna.Field{Source: "a", Version: "3", Start: len(prefix), End: len(prefix + value), Value: value}
	g := f
	g.Unit, g.Source = 1, "b"
	exchange := &lacuna.Exchange{Attempt: "winning", Fields: []lacuna.Field{f, g}}
	reference := lacuna.Rules{Exchange: exchange, Decide: func(int, lacuna.Span) lacuna.Action { return lacuna.Reference }}
	out, err = scope.Protect(ctx, in, reference)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	texts := out.Texts()
	if texts[0] == texts[1] || texts[2] != prefix+lacuna.Marker || strings.Contains(strings.Join(texts, ""), value) {
		t.Fatal("identical inputs did not preserve occurrence-specific access")
	}
	other, err := engine.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	defer other.Close()
	if blocked, err := other.Protect(ctx, in, reference); blocked != nil || !errors.Is(err, lacuna.ErrBusy) {
		t.Fatal("a second scope exceeded the engine's vault limit")
	}
	masked, err := other.Protect(ctx, in, lacuna.Rules{})
	if err != nil || masked.Vault() != nil {
		t.Fatal("a full vault budget blocked permanent masking")
	}
	masked.Close()
	reply := lacuna.FinalReply{Attempt: "winning", Text: strings.Join(texts, "\n")}
	parts, err := out.Vault().Resolve(ctx, reply, func(_ context.Context, ref lacuna.FieldRef) bool {
		return ref.Source == "b" && ref.Version == "3" && ref.Unit == 1
	})
	if err != nil {
		t.Fatal(err)
	}
	shown := 0
	for _, part := range parts {
		if r, ok := part.(lacuna.Revealed); ok {
			shown++
			if r.Value() != value || r.Field.Source != "b" {
				t.Fatal("unauthorized or incorrect source")
			}
		}
	}
	if shown != 1 || strings.Contains(fmt.Sprintf("%#v", parts), value) {
		t.Fatal("expected one private value hidden from debug output")
	}
	if _, err := out.Vault().Resolve(ctx, reply, nil); !errors.Is(err, lacuna.ErrClosed) {
		t.Fatal("vault accepted a second use")
	}
	exchange.Attempt = "next"
	next, err := other.Protect(ctx, in, reference)
	if err != nil {
		t.Fatal(err)
	}
	next.Close()
	next.Close()
	if engine.Stats().Vaults != 0 {
		t.Fatal("closed vault still occupied a slot")
	}
	exchange.Fields[0].Value = "stale"
	if bad, err := scope.Protect(ctx, in, reference); bad != nil || !errors.Is(err, lacuna.ErrInvalid) {
		t.Fatal("stale origin was accepted")
	}
}
