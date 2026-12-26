package lacuna

import (
	"cmp"
	"context"
	"slices"
	"strings"
)

// Protected holds the request projection and, when needed, its private vault.
// Close the exchange on completion, failure, cancellation or a model switch.
type Protected struct {
	texts []string
	vault *Vault
}

// Texts returns the protected texts in input order. Unit contexts are omitted.
func (p *Protected) Texts() []string { return slices.Clone(p.texts) }

// Vault returns nil when no reversible references were issued.
func (p *Protected) Vault() *Vault { return p.vault }

// Close retires all reversible references. It is safe to call repeatedly.
func (p *Protected) Close() { p.vault.Close() }

// Protect analyzes the units and applies the current rules atomically. Keep
// inputs immutable throughout the call. A refusal returns a *Rejected and no
// projection. Cancellation of ctx also retires any issued vault.
//
// An exchange can declare up to 256 nonoverlapping fields totaling 64 KiB.
// A request can contain up to 65,536 findings. Exceeding a limit returns ErrLimit.
// Each engine can have up to Limits.Queue open vaults. Protect returns ErrBusy
// if a reversible reference would require another. Permanent masking stays available.
func (s *Scope) Protect(ctx context.Context, in []Unit, rules Rules) (*Protected, error) {
	if len(in) > MaxUnits {
		return nil, ErrLimit
	}
	units := slices.Clone(in)
	exchange, err := rules.Exchange.bind(units)
	if err != nil {
		return nil, err
	}
	evidence, err := s.Analyze(ctx, units)
	if err != nil {
		return nil, err
	}
	return project(ctx, s.ctx, s.e.vaults, units, evidence, rules.Decide, rules.Mask, exchange)
}

type patch struct {
	start, end   int
	action       Action
	field        *Field
	spans        []Span
	requestedRef bool
	fallback     bool
}

func formatMask(fn MaskFunc, e MaskEvent) (string, error) {
	if fn == nil {
		return Marker, nil
	}
	out := fn(e)
	if out == "" {
		return Marker, nil
	}
	if !validMaskText(out) {
		return "", ErrInvalid
	}
	return out, nil
}

func project(ctx, scope context.Context, vaults chan struct{}, units []Unit, evidence []Evidence, decide func(int, Span) Action, maskFn MaskFunc, exchange Exchange) (*Protected, error) {
	if len(evidence) != len(units) {
		return nil, ErrInvalid
	}
	format, err := exchange.Format.normalize()
	if err != nil {
		return nil, err
	}
	exchange.Format = format

	plan := make([][]patch, len(units))
	for i := range exchange.Fields {
		f := &exchange.Fields[i]
		// A declared field is independently sensitive. It can become
		// reversible only if an exact finding also requests Reference.
		plan[f.Unit] = append(plan[f.Unit], patch{start: f.Start, end: f.End, action: Allow, field: f})
	}
	refusal := Rejected{Complete: true}
	for i, ev := range evidence {
		var reason Reason
		if ev.Unlocated {
			reason |= MissingRange
		}
		for _, span := range ev.Spans {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if scope.Err() != nil {
				return nil, ErrClosed
			}
			if !validRange(units[i].Text, span.Start, span.End) {
				return nil, ErrInvalid
			}
			action := Mask
			if decide != nil {
				action = decide(i, span)
			}
			switch action {
			case Reject:
				reason |= PolicyDenied
			case Allow, Mask, Reference:
				plan[i] = append(plan[i], patch{
					start:        span.Start,
					end:          span.End,
					action:       action,
					spans:        []Span{span},
					requestedRef: action == Reference,
				})
			default:
				return nil, ErrInvalid
			}
		}
		if reason != 0 {
			refusal.add(i, reason)
		}
	}
	if refusal.Reason != 0 {
		return nil, &refusal
	}

	out := &Protected{texts: make([]string, len(units))}
	var entries map[string]vaultEntry
	releaseEntries := func() {
		if entries == nil {
			return
		}
		for _, item := range entries {
			clear(item.value)
		}
		entries = nil
		<-vaults
	}
	defer releaseEntries()

	globalIdx := 0
	for i, u := range units {
		var b strings.Builder
		cursor := 0
		unitIdx := 0
		for _, p := range mergePatches(plan[i]) {
			b.WriteString(u.Text[cursor:p.start])
			if p.action == Reference {
				if entries == nil {
					// Acquire before copying the first sensitive value.
					select {
					case vaults <- struct{}{}:
					default:
						return nil, ErrBusy
					}
					entries = make(map[string]vaultEntry)
				}
				b.WriteString(issue(entries, *p.field, exchange.Format))
			} else {
				var fieldRef *FieldRef
				if p.field != nil {
					ref := FieldRef{
						Attempt: exchange.Attempt,
						Unit:    p.field.Unit,
						Start:   p.field.Start,
						End:     p.field.End,
						Source:  p.field.Source,
						Version: p.field.Version,
					}
					fieldRef = &ref
				}
				var spansCopy []Span
				if len(p.spans) > 0 {
					spansCopy = slices.Clone(p.spans)
				}
				tag, err := formatMask(maskFn, MaskEvent{
					Unit:      i,
					Start:     p.start,
					End:       p.end,
					Index:     globalIdx,
					UnitIndex: unitIdx,
					Spans:     spansCopy,
					Field:     fieldRef,
					Fallback:  p.fallback,
				})
				if err != nil {
					return nil, err
				}
				b.WriteString(tag)
				globalIdx++
				unitIdx++
			}
			cursor = p.end
		}
		if cursor == 0 {
			out.texts[i] = u.Text
		} else {
			b.WriteString(u.Text[cursor:])
			out.texts[i] = b.String()
		}
	}
	if len(entries) != 0 {
		out.vault = newVault(ctx, scope, vaults, exchange, entries)
		entries = nil
	}
	if err := ctx.Err(); err != nil {
		out.Close()
		return nil, err
	}
	if scope.Err() != nil {
		out.Close()
		return nil, ErrClosed
	}
	return out, nil
}

// Adjacent occurrences remain distinct. Any discrepancy in overlapping
// boundaries makes the full union irreversible.
func mergePatches(patches []patch) []patch {
	slices.SortFunc(patches, func(a, b patch) int {
		if a.start != b.start {
			return cmp.Compare(a.start, b.start)
		}
		return cmp.Compare(a.end, b.end)
	})
	result := patches[:0]
	for len(patches) > 0 {
		p := patches[0]
		patches = patches[1:]
		exact := true
		for len(patches) > 0 && patches[0].start < p.end {
			q := patches[0]
			patches = patches[1:]
			exact = exact && p.start == q.start && p.end == q.end
			if q.action == Mask || p.action == Allow {
				p.action = q.action
			}
			if q.field != nil {
				if p.field != nil && p.field != q.field {
					exact = false
				}
				p.field = q.field
			}
			p.requestedRef = p.requestedRef || q.requestedRef
			if len(q.spans) > 0 {
				p.spans = append(p.spans, q.spans...)
			}
			p.end = max(p.end, q.end)
		}
		if p.action == Allow && p.field == nil {
			continue
		}
		if !exact {
			p.field = nil
		}
		if !exact || p.action != Reference || p.field == nil {
			p.fallback = p.requestedRef
			p.action = Mask
		}
		result = append(result, p)
	}
	return result
}
