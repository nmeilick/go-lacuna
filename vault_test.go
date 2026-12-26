package lacuna

import (
	"context"
	"errors"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func TestStrictestPolicyCoversEntireFinding(t *testing.T) {
	ctx := t.Context()
	units := []Unit{{Text: "abcdefg"}}
	ex := Exchange{Attempt: "a", Fields: []Field{{
		Source: "email", Version: "1", Start: 1, End: 5, Value: "bcde",
	}}}
	decide := func(_ int, span Span) Action {
		if span.Label == "WEB_PII_SENSITIVE" {
			return Reference
		}
		return Mask
	}
	ev := []Evidence{{Spans: []Span{
		{Start: 1, End: 5, Label: "WEB_PII_SENSITIVE"},
		{Start: 3, End: 6, Label: "GENERIC_PASSWORD_SECRET"},
	}}}
	out, err := project(ctx, ctx, nil, units, ev, decide, nil, ex)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if out.Vault() != nil || out.Texts()[0] != "a"+Marker+"g" {
		t.Fatal("overlap did not force a permanent mask over the union")
	}
	ev[0].Spans = []Span{
		{Start: 1, End: 6, Label: "GENERIC_PASSWORD_SECRET"},
		{Start: 1, End: 6, Label: "WEB_PII_SENSITIVE"},
	}
	out, err = project(ctx, ctx, nil, units, ev, func(_ int, s Span) Action {
		if s.Label == "WEB_PII_SENSITIVE" {
			return Reference
		}
		return Allow
	}, nil, ex)
	if err != nil || out.Vault() != nil || out.Texts()[0] != "a"+Marker+"g" {
		t.Fatal("a narrower field authorized a different span")
	}
	ev[0].Spans = nil
	out, err = project(ctx, ctx, nil, units, ev, decide, nil, ex)
	if err != nil || out.Texts()[0] != "a"+Marker+"fg" || out.Vault() != nil {
		t.Fatal("missed detection exposed a declared sensitive field")
	}

	ev = make([]Evidence, 65)
	for i := range ev {
		ev[i].Unlocated = true
	}
	ev[0].Spans = []Span{{Start: 0, End: 1}}
	units = make([]Unit, len(ev))
	units[0].Text = "x"
	out, err = project(ctx, ctx, nil, units, ev, func(int, Span) Action { return Reject }, nil, Exchange{})
	var r *Rejected
	if out != nil || !errors.As(err, &r) || r.Reason != MissingRange|PolicyDenied || r.Complete || len(r.Units) != 64 {
		t.Fatal("partial refusal must not claim completeness or supply sendable output")
	}
}

func TestMaskAndTokenCustomization(t *testing.T) {
	ctx := t.Context()
	units := []Unit{{Text: "pw=banana key=AKIA1234"}, {Text: "other=mango"}}
	ev := []Evidence{
		{Spans: []Span{
			{Start: 3, End: 9, Label: "GENERIC_PASSWORD_SECRET", Confidence: 0.9},
			{Start: 14, End: 22, Label: "CLOUD_KEY", Confidence: 0.99},
		}},
		{Spans: []Span{
			{Start: 6, End: 11, Label: "GENERIC_PASSWORD_SECRET", Confidence: 0.8},
		}},
	}

	// StaticMask
	out, err := project(ctx, ctx, nil, units, ev, nil, StaticMask("***"), Exchange{})
	if err != nil {
		t.Fatal(err)
	}
	if out.Texts()[0] != "pw=*** key=***" || out.Texts()[1] != "other=***" {
		t.Fatalf("StaticMask got %q", out.Texts())
	}

	// LabeledMask
	out, err = project(ctx, ctx, nil, units, ev, nil, LabeledMask("<", ">"), Exchange{})
	if err != nil {
		t.Fatal(err)
	}
	if out.Texts()[0] != "pw=<GENERIC_PASSWORD_SECRET> key=<CLOUD_KEY>" || out.Texts()[1] != "other=<GENERIC_PASSWORD_SECRET>" {
		t.Fatalf("LabeledMask got %q", out.Texts())
	}

	// NumberedMask (stateless across repeated calls)
	numMask := NumberedMask("<REDACTED_", "_", ">")
	out, err = project(ctx, ctx, nil, units, ev, nil, numMask, Exchange{})
	if err != nil {
		t.Fatal(err)
	}
	if out.Texts()[0] != "pw=<REDACTED_GENERIC_PASSWORD_SECRET_1> key=<REDACTED_CLOUD_KEY_2>" ||
		out.Texts()[1] != "other=<REDACTED_GENERIC_PASSWORD_SECRET_3>" {
		t.Fatalf("NumberedMask got %q", out.Texts())
	}

	// Custom callback sees merged spans, fallback flag, unit/global indices, and empty->Marker fallback.
	var seen []MaskEvent
	ex := Exchange{
		Attempt: "att-1",
		Fields:  []Field{{Unit: 0, Start: 3, End: 9, Source: "env.pw", Version: "v1", Value: "banana"}},
	}
	evOverlap := []Evidence{{Spans: []Span{
		{Start: 3, End: 9, Label: "GENERIC_PASSWORD_SECRET", Confidence: 0.7},
		{Start: 3, End: 10, Label: "SIGNING_APP_SECRET", Confidence: 0.95},
	}}, ev[1]}
	out, err = project(ctx, ctx, nil, units, evOverlap, func(unit int, _ Span) Action {
		if unit == 0 {
			return Reference
		}
		return Mask
	}, func(e MaskEvent) string {
		seen = append(seen, e)
		if e.Unit == 1 {
			return "" // falls back to Marker
		}
		return "[CUSTOM:" + e.Label("NONE") + "]"
	}, ex)
	if err != nil {
		t.Fatal(err)
	}
	if len(seen) != 2 || !seen[0].Fallback || len(seen[0].Spans) != 2 || seen[0].Field != nil || seen[0].Index != 0 || seen[1].Index != 1 || seen[1].UnitIndex != 0 {
		t.Fatalf("unexpected MaskEvents: %+v", seen)
	}
	if out.Texts()[0] != "pw=[CUSTOM:SIGNING_APP_SECRET]key=AKIA1234" || out.Texts()[1] != "other="+Marker {
		t.Fatalf("custom callback output mismatch: %q", out.Texts())
	}

	// Invalid MaskFunc output releases acquired vault slot and returns ErrInvalid.
	vaults := make(chan struct{}, 1)
	exRef := Exchange{
		Attempt: "att-2",
		TTL:     time.Minute,
		Fields:  []Field{{Unit: 0, Start: 3, End: 9, Source: "env.pw", Version: "v1", Value: "banana"}},
	}
	_, err = project(ctx, ctx, vaults, units, ev, func(unit int, span Span) Action {
		if unit == 0 && span.Start == 3 {
			return Reference
		}
		return Mask
	}, StaticMask("\xff"), exRef)
	if !errors.Is(err, ErrInvalid) || len(vaults) != 0 {
		t.Fatalf("invalid mask return: err=%v vaults=%d", err, len(vaults))
	}

	// Custom TokenFormat on Exchange: custom prefix/suffix and custom DeniedMask.
	exFmt := Exchange{
		Attempt: "att-3",
		TTL:     time.Minute,
		Fields:  []Field{{Unit: 0, Start: 3, End: 9, Source: "env.pw", Version: "v1", Value: "banana"}},
		Format:  TokenFormat{Prefix: "«tok:", Suffix: "»", DeniedMask: "«denied»"},
	}
	out, err = project(ctx, ctx, vaults, units[:1], ev[:1], func(_ int, span Span) Action {
		if span.Start == 3 {
			return Reference
		}
		return Allow
	}, nil, exFmt)
	if err != nil || out.Vault() == nil {
		t.Fatalf("custom token format failed: %v", err)
	}
	defer out.Close()
	gotText := out.Texts()[0]
	if !strings.HasPrefix(gotText, "pw=«tok:") || !strings.Contains(gotText, "» key=AKIA1234") {
		t.Fatalf("unexpected custom token text: %q", gotText)
	}
	parts, err := out.Vault().Resolve(ctx, FinalReply{Attempt: "att-3", Text: gotText}, func(context.Context, FieldRef) bool {
		return false // deny -> must emit custom DeniedMask
	})
	if err != nil || len(parts) != 3 || parts[1] != Literal("«denied»") {
		t.Fatalf("denied resolve got %#v, %v", parts, err)
	}

	// Self-overlapping TokenFormat.Prefix ("{{") must detect repeated tokens even
	// when preceded by an extra '{' byte, masking both instead of revealing the second.
	exOverlap := Exchange{
		Attempt: "att-overlap",
		TTL:     time.Minute,
		Fields:  []Field{{Unit: 0, Start: 3, End: 9, Source: "env.pw", Version: "v1", Value: "banana"}},
		Format:  TokenFormat{Prefix: "{{", Suffix: "}}", DeniedMask: "«denied»"},
	}
	out, err = project(ctx, ctx, vaults, units[:1], ev[:1], func(_ int, span Span) Action {
		if span.Start == 3 {
			return Reference
		}
		return Allow
	}, nil, exOverlap)
	if err != nil || out.Vault() == nil {
		t.Fatalf("self-overlapping token format failed: %v", err)
	}
	tok := strings.TrimPrefix(strings.Split(out.Texts()[0], " ")[0], "pw=")
	repText := "{" + tok + "} and " + tok
	parts, err = out.Vault().Resolve(ctx, FinalReply{Attempt: "att-overlap", Text: repText}, func(context.Context, FieldRef) bool {
		t.Fatal("repeated self-overlapping token must not invoke authorizer")
		return true
	})
	if err != nil {
		t.Fatalf("self-overlapping resolve failed: %v", err)
	}
	var joined strings.Builder
	for _, p := range parts {
		lit, ok := p.(Literal)
		if !ok {
			t.Fatalf("repeated self-overlapping token was revealed: %#v", p)
		}
		joined.WriteString(string(lit))
	}
	if joined.String() != "{«denied»} and «denied»" {
		t.Fatalf("unexpected repeated resolve text: %q", joined.String())
	}
	out.Close()

	// Panic inside MaskFunc after acquiring a vault slot must release the slot.
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("expected panic from MaskFunc")
			}
		}()
		_, _ = project(ctx, ctx, vaults, units, ev, func(unit int, span Span) Action {
			if unit == 0 && span.Start == 3 {
				return Reference
			}
			return Mask
		}, func(MaskEvent) string { panic("boom") }, exRef)
	}()
	if len(vaults) != 0 {
		t.Fatalf("MaskFunc panic leaked vault slot: %d", len(vaults))
	}

	// Mismatched TokenFormat delimiters rejected upfront by Exchange.bind.
	badEx := &Exchange{
		Attempt: "att-bad",
		Fields:  exFmt.Fields,
		Format:  TokenFormat{Prefix: "«tok:"},
	}
	if _, err := badEx.bind(units[:1]); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for mismatched TokenFormat delimiters, got %v", err)
	}
}

func TestVaultLifetime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx := t.Context()
		vaults := make(chan struct{}, 1)
		makeReply := func(scope context.Context) (*Vault, FinalReply) {
			u := []Unit{{Text: "test"}}
			ev := []Evidence{{Spans: []Span{{Start: 0, End: 4}}}}
			ex := Exchange{Attempt: "a", TTL: time.Minute, Fields: []Field{{
				Source: "email", Version: "1", End: 4, Value: u[0].Text,
			}}}
			out, err := project(ctx, scope, vaults, u, ev, func(int, Span) Action { return Reference }, nil, ex)
			if err != nil || out.Vault() == nil {
				t.Fatalf("expected a reversible field, got %v", err)
			}
			t.Cleanup(out.Close)
			return out.Vault(), FinalReply{"a", out.Texts()[0]}
		}
		allow := func(context.Context, FieldRef) bool { return true }
		v, reply := makeReply(ctx)
		reply.Attempt = "losing"
		if parts, err := v.Resolve(ctx, reply, allow); parts != nil || !errors.Is(err, ErrInvalid) {
			t.Fatal("accepted the wrong attempt")
		}
		v, reply = makeReply(ctx)
		reply.Text = strings.Repeat(reply.Text, 2)
		parts, err := v.Resolve(ctx, reply, func(context.Context, FieldRef) bool {
			t.Fatal("repeated markers should not trigger authorization")
			return true
		})
		if err != nil || len(parts) != 2 || parts[0] != Literal(Marker) || parts[1] != Literal(Marker) {
			t.Fatal("repeated marker was not masked")
		}
		v, reply = makeReply(ctx)
		time.Sleep(time.Minute)
		synctest.Wait()
		if parts, err := v.Resolve(ctx, reply, allow); parts != nil || !errors.Is(err, ErrClosed) {
			t.Fatal("expired vault still active")
		}
		scope, cancel := context.WithCancel(ctx)
		defer cancel()
		v, reply = makeReply(scope)
		parts, err = v.Resolve(ctx, reply, func(check context.Context, _ FieldRef) bool {
			cancel()
			<-check.Done()
			return true
		})
		if parts != nil || !errors.Is(err, ErrClosed) {
			t.Fatal("closing the scope during authorization allowed disclosure")
		}
		synctest.Wait()
		if len(vaults) != 0 {
			t.Fatal("closing the scope retained the occupied vault slot")
		}
	})
}
