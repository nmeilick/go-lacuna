package lacuna

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// FieldRef identifies the authoritative origin of one placeholder. A model
// can move a token. Always show the source separately from the model's words.
type FieldRef struct {
	Attempt, Source, Version string
	Unit, Start, End         int
}

// Authorizer checks current access to the exact field and version for the
// direct viewer of the winning answer. Respect ctx and deny on uncertainty.
type Authorizer func(ctx context.Context, ref FieldRef) bool

// FinalReply is the complete, winning plain-text answer selected by trusted
// application code. Attempt must come from the transport, never the model.
type FinalReply struct {
	Attempt string
	Text    string
}

// Part is either Literal or Revealed. Render parts as inert text in a private
// view. Never interpolate them into commands, markup, tools, history or logs.
type Part interface{ replyPart() }

// Literal is untrusted reply text or a permanent mask.
type Literal string

func (Literal) replyPart() {}

// Revealed holds an authorized value for private display only.
type Revealed struct {
	Field FieldRef
	value string
}

func (Revealed) replyPart() {}

// Value returns the original sensitive field. Limit its lifetime to the view.
func (r Revealed) Value() string { return r.value }

// String omits the sensitive value.
func (Revealed) String() string { return Marker }

// GoString omits the sensitive value.
func (Revealed) GoString() string { return Marker }

type vaultEntry struct {
	ref   FieldRef
	value []byte
}

func issue(entries map[string]vaultEntry, f Field, format TokenFormat) string {
	var id [16]byte
	rand.Read(id[:])
	token := format.Prefix + hex.EncodeToString(id[:]) + format.Suffix
	entries[token] = vaultEntry{
		ref: FieldRef{
			Unit: f.Unit, Start: f.Start, End: f.End,
			Source: strings.Clone(f.Source), Version: strings.Clone(f.Version),
		},
		value: []byte(f.Value),
	}
	return token
}

// Vault owns a single use of the reversible references issued by Protect.
// It is safe to close concurrently with Resolve.
type Vault struct{ state *vaultState }

type vaultState struct {
	mu         sync.Mutex
	life       context.Context
	cancel     context.CancelFunc
	scope      context.Context
	stopScope  func() bool
	vaults     <-chan struct{}
	attempt    string
	prefix     string
	tokenSize  int
	deniedMask string
	entries    map[string]vaultEntry
	claimed    bool
}

func newVault(ctx, scope context.Context, vaults <-chan struct{}, e Exchange, entries map[string]vaultEntry) *Vault {
	life, cancel := context.WithTimeout(ctx, e.TTL)
	prefix := e.Format.Prefix
	if prefix == "" {
		prefix = DefaultTokenPrefix
	}
	suffix := e.Format.Suffix
	if suffix == "" {
		suffix = DefaultTokenSuffix
	}
	deniedMask := e.Format.DeniedMask
	if deniedMask == "" {
		deniedMask = Marker
	}
	v := &Vault{state: &vaultState{
		life: life, cancel: cancel, scope: scope, stopScope: context.AfterFunc(scope, cancel),
		attempt: strings.Clone(e.Attempt), prefix: prefix, tokenSize: len(prefix) + 32 + len(suffix),
		deniedMask: deniedMask, entries: entries, vaults: vaults,
	}}
	context.AfterFunc(life, v.Close)
	return v
}

// Close invalidates all references and clears the vault's copies of the values.
// It cannot erase strings already returned to the caller.
func (v *Vault) Close() {
	if v == nil || v.state == nil {
		return
	}
	s := v.state
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.entries == nil {
		return
	}
	for _, item := range s.entries {
		clear(item.value)
	}
	s.entries = nil
	<-s.vaults
	s.vaults = nil
	s.stopScope()
	s.cancel()
	s.stopScope, s.cancel, s.life, s.scope = nil, nil, nil, nil
}

func (s *vaultState) active() bool {
	if s.entries == nil || s.scope.Err() != nil || s.life.Err() != nil {
		return false
	}
	deadline, ok := s.life.Deadline()
	return ok && time.Now().Before(deadline)
}

// Resolve consumes the vault, even on a failed attempt. Each exact reference
// must appear once in the complete answer and pass current authorization.
// Repeated and denied references stay masked. Unknown text remains literal.
// The reply is limited to 1 MiB and 512 matches to bound expansion and work.
func (v *Vault) Resolve(ctx context.Context, reply FinalReply, auth Authorizer) ([]Part, error) {
	if v == nil || v.state == nil {
		return nil, ErrClosed
	}
	s := v.state
	s.mu.Lock()
	if s.claimed || !s.active() {
		s.mu.Unlock()
		return nil, ErrClosed
	}
	s.claimed = true
	defer v.Close()
	// Never hold the lock over a caller callback. Only metadata leaves
	// the lock until we have rechecked expiry and cancellation.
	refs := make(map[string]FieldRef, len(s.entries))
	for token, item := range s.entries {
		ref := item.ref
		ref.Attempt = s.attempt
		refs[token] = ref
	}
	life := s.life
	prefix := s.prefix
	tokenSize := s.tokenSize
	deniedMask := s.deniedMask
	s.mu.Unlock()

	if len(reply.Text) > 1<<20 {
		return nil, ErrLimit
	}
	if ctx == nil || auth == nil || reply.Attempt != s.attempt || !utf8.ValidString(reply.Text) {
		return nil, ErrInvalid
	}
	checkCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(life, cancel)
	defer stop()

	type match struct {
		pos   int
		token string
	}
	var matches []match
	counts := make(map[string]int)
	for i := 0; i+tokenSize <= len(reply.Text); {
		next := strings.Index(reply.Text[i:], prefix)
		if next < 0 || i+next+tokenSize > len(reply.Text) {
			break
		}
		i += next
		token := reply.Text[i : i+tokenSize]
		if _, ok := refs[token]; !ok {
			i++
			continue
		}
		if len(matches) == 512 {
			return nil, ErrLimit
		}
		matches = append(matches, match{i, token})
		counts[token]++
		i += tokenSize
	}

	allowed := make(map[string]bool)
	for _, m := range matches {
		if checkCtx.Err() != nil {
			break
		}
		if counts[m.token] == 1 {
			allowed[m.token] = auth(checkCtx, refs[m.token])
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !s.active() {
		return nil, ErrClosed
	}
	var parts []Part
	pos := 0
	for _, m := range matches {
		if pos < m.pos {
			parts = append(parts, Literal(reply.Text[pos:m.pos]))
		}
		if allowed[m.token] {
			parts = append(parts, Revealed{refs[m.token], string(s.entries[m.token].value)})
		} else {
			parts = append(parts, Literal(deniedMask))
		}
		pos = m.pos + tokenSize
	}
	if pos < len(reply.Text) {
		parts = append(parts, Literal(reply.Text[pos:]))
	}
	return parts, nil
}
