package detect

import (
	"bytes"
	"container/heap"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The v10 vocabulary uses Unicode characters, with UTF-8 bytes for characters
// outside the vocabulary. Even those bytes refer to the full original rune.
type token struct {
	id, start, end int
}

type addedToken struct {
	ID      int
	Content string
	LStrip  bool
}

type merge struct{ rank, id uint32 }

// mergeTable is a pointer-free open-addressed hash table mapping
// (uint64(left)<<32 | uint64(right)) -> (uint64(rank)<<32 | uint64(id)).
// Storing keys+1 distinguishes empty slots (0) without GC pointer scanning.
type mergeSlot struct {
	key uint64 // (uint64(left)<<32 | uint64(right)) + 1; 0 means empty
	val uint64 // (uint64(rank)<<32 | uint64(id))
}

type mergeTable struct {
	slots []mergeSlot
	mask  uint64
}

func newMergeTable(count int) mergeTable {
	size := 1
	for size < count*2 {
		size <<= 1
	}
	return mergeTable{
		slots: make([]mergeSlot, size),
		mask:  uint64(size - 1),
	}
}

func mix64(k uint64) uint64 {
	k ^= k >> 33
	k *= 0xff51afd7ed558ccd
	k ^= k >> 33
	k *= 0xc4ceb9fe1a85ec53
	return k ^ (k >> 33)
}

func (m *mergeTable) insertIfAbsent(left, right, rank, id uint32) {
	k := (uint64(left)<<32 | uint64(right)) + 1
	idx := mix64(k) & m.mask
	for {
		s := &m.slots[idx]
		if s.key == 0 {
			s.key = k
			s.val = uint64(rank)<<32 | uint64(id)
			return
		}
		if s.key == k {
			return
		}
		idx = (idx + 1) & m.mask
	}
}

func (m *mergeTable) lookup(left, right uint32) (merge, bool) {
	k := (uint64(left)<<32 | uint64(right)) + 1
	idx := mix64(k) & m.mask
	for {
		s := m.slots[idx]
		if s.key == k {
			return merge{rank: uint32(s.val >> 32), id: uint32(s.val)}, true
		}
		if s.key == 0 {
			return merge{}, false
		}
		idx = (idx + 1) & m.mask
	}
}

type tokenizer struct {
	ascii                     [128]int32
	characters                map[rune]int
	fallback                  [256]int
	added                     [256][]addedToken
	merges                    mergeTable
	bos, eos, space, maxBytes int
}

var errTokenizer = errors.New("lacuna: invalid tokenizer")

// vocabTable is a temporary arena-backed string->id open-addressed hash table
// used only during loadTokenizer to avoid 1.4M heap string allocations.
type vocabSlot struct {
	hash   uint64
	offset uint32
	length uint16
	id     int32 // -1 means empty
}

type vocabTable struct {
	arena []byte
	slots []vocabSlot
	mask  uint64
}

func newVocabTable(capEntries int) *vocabTable {
	size := 1
	for size < capEntries*2 {
		size <<= 1
	}
	slots := make([]vocabSlot, size)
	for i := range slots {
		slots[i].id = -1
	}
	return &vocabTable{
		arena: make([]byte, 0, 3<<20),
		slots: slots,
		mask:  uint64(size - 1),
	}
}

func hashBytes(b []byte) uint64 {
	// FNV-1a + finalizer for fast short-string hashing.
	h := uint64(14695981039346656037)
	for _, c := range b {
		h ^= uint64(c)
		h *= 1099511628211
	}
	return mix64(h)
}

func (v *vocabTable) put(s []byte, id int32) {
	h := hashBytes(s)
	off := uint32(len(v.arena))
	v.arena = append(v.arena, s...)
	idx := h & v.mask
	for {
		sl := &v.slots[idx]
		if sl.id < 0 {
			sl.hash = h
			sl.offset = off
			sl.length = uint16(len(s))
			sl.id = id
			return
		}
		if sl.hash == h && int(sl.length) == len(s) && bytes.Equal(v.arena[sl.offset:sl.offset+uint32(sl.length)], s) {
			sl.id = id
			return
		}
		idx = (idx + 1) & v.mask
	}
}

func (v *vocabTable) get(s []byte) (int, bool) {
	h := hashBytes(s)
	idx := h & v.mask
	for {
		sl := v.slots[idx]
		if sl.id < 0 {
			return 0, false
		}
		if sl.hash == h && int(sl.length) == len(s) && bytes.Equal(v.arena[sl.offset:sl.offset+uint32(sl.length)], s) {
			return int(sl.id), true
		}
		idx = (idx + 1) & v.mask
	}
}

func loadTokenizer(data []byte) (*tokenizer, error) {
	// Fast streaming scan of the authenticated tokenizer.json eliminates ~1.4M
	// transient Go heap string allocations from encoding/json.Unmarshal.
	if t, ok := loadTokenizerFast(data); ok {
		return t, nil
	}
	return loadTokenizerJSON(data)
}

func loadTokenizerFast(data []byte) (*tokenizer, bool) {
	// Locate top-level "added_tokens", "vocab", and "merges" sections.
	addedStart, addedEnd, ok := findJSONSection(data, `"added_tokens"`, '[', ']')
	if !ok {
		return nil, false
	}
	var added []addedToken
	if err := json.Unmarshal(data[addedStart:addedEnd], &added); err != nil {
		return nil, false
	}

	vocabStart, vocabEnd, ok := findJSONSection(data, `"vocab"`, '{', '}')
	if !ok {
		return nil, false
	}
	mergesStart, mergesEnd, ok := findJSONSection(data, `"merges"`, '[', ']')
	if !ok {
		return nil, false
	}

	vt := newVocabTable(256000)
	t := &tokenizer{
		characters: make(map[rune]int, 32768),
		merges:     newMergeTable(580604),
	}
	for i := range t.ascii {
		t.ascii[i] = -1
	}

	// Stream "vocab": { "literal": id, ... }
	pos := vocabStart + 1
	end := vocabEnd - 1
	var strBuf [512]byte
	vocabCount := 0
	for {
		pos = skipWS(data, pos, end)
		if pos >= end {
			break
		}
		if data[pos] == ',' {
			pos++
			continue
		}
		if data[pos] != '"' {
			return nil, false
		}
		lit, next, ok := readJSONString(data, pos, end, strBuf[:0])
		if !ok {
			return nil, false
		}
		pos = skipWS(data, next, end)
		if pos >= end || data[pos] != ':' {
			return nil, false
		}
		pos = skipWS(data, pos+1, end)
		id, next, ok := readJSONInt(data, pos, end)
		if !ok {
			return nil, false
		}
		pos = next
		if vocabCount >= 256000 || len(lit) > 65535 {
			return nil, false
		}
		vt.put(lit, int32(id))
		vocabCount++
		t.maxBytes = max(t.maxBytes, len(lit))
		if r, n := utf8.DecodeRune(lit); n == len(lit) {
			if r < 128 {
				t.ascii[r] = int32(id)
			}
			t.characters[r] = id
		}
	}
	if vocabCount != 256000 {
		return nil, false
	}

	var okBos, okEos, okSpace bool
	t.bos, okBos = vt.get([]byte("<bos>"))
	t.eos, okEos = vt.get([]byte("<eos>"))
	t.space, okSpace = vt.get([]byte("▁"))
	if !okBos || !okEos || !okSpace {
		return nil, false
	}
	for i := range t.fallback {
		var key [6]byte
		kb := fmt.Appendf(key[:0], "<0x%02X>", i)
		id, ok := vt.get(kb)
		if !ok && i < utf8.RuneSelf {
			id, ok = t.characters[rune(i)]
		}
		if !ok {
			return nil, false
		}
		t.fallback[i] = id
	}
	for _, a := range added {
		if a.Content == "" {
			return nil, false
		}
		b := a.Content[0]
		t.added[b] = append(t.added[b], a)
	}
	for _, group := range t.added {
		slices.SortFunc(group, func(a, b addedToken) int { return len(b.Content) - len(a.Content) })
	}

	// Stream "merges": [ ["a", "b"], ... ] using a stack buffer so a+b never allocates.
	pos = mergesStart + 1
	end = mergesEnd - 1
	rank := uint32(0)
	var combBuf [512]byte
	for {
		pos = skipWS(data, pos, end)
		if pos >= end {
			break
		}
		if data[pos] == ',' {
			pos++
			continue
		}
		if data[pos] != '[' {
			return nil, false
		}
		pos = skipWS(data, pos+1, end)
		if pos >= end || data[pos] != '"' {
			return nil, false
		}
		leftBytes, next, ok := readJSONString(data, pos, end, combBuf[:0])
		if !ok {
			return nil, false
		}
		leftLen := len(leftBytes)
		pos = skipWS(data, next, end)
		if pos >= end || data[pos] != ',' {
			return nil, false
		}
		pos = skipWS(data, pos+1, end)
		if pos >= end || data[pos] != '"' {
			return nil, false
		}
		combined, next, ok := readJSONString(data, pos, end, leftBytes)
		if !ok {
			return nil, false
		}
		rightBytes := combined[leftLen:]
		pos = skipWS(data, next, end)
		if pos >= end || data[pos] != ']' {
			return nil, false
		}
		pos++
		if rank >= 580604 {
			return nil, false
		}
		if l, okL := vt.get(leftBytes); okL {
			if r, okR := vt.get(rightBytes); okR {
				if id, okC := vt.get(combined); okC {
					t.merges.insertIfAbsent(uint32(l), uint32(r), rank, uint32(id))
				}
			}
		}
		rank++
	}
	if rank != 580604 {
		return nil, false
	}
	return t, true
}

func skipWS(b []byte, pos, end int) int {
	for pos < end {
		c := b[pos]
		if c != ' ' && c != '\n' && c != '\r' && c != '\t' {
			break
		}
		pos++
	}
	return pos
}

func readJSONInt(b []byte, pos, end int) (int, int, bool) {
	if pos >= end {
		return 0, pos, false
	}
	neg := false
	if b[pos] == '-' {
		neg = true
		pos++
	}
	start := pos
	val := 0
	for pos < end && b[pos] >= '0' && b[pos] <= '9' {
		val = val*10 + int(b[pos]-'0')
		pos++
	}
	if pos == start {
		return 0, pos, false
	}
	if neg {
		val = -val
	}
	return val, pos, true
}

func readJSONString(b []byte, pos, end int, dst []byte) ([]byte, int, bool) {
	pos++ // skip opening '"'
	start := pos
	for pos < end {
		c := b[pos]
		if c == '"' {
			dst = append(dst, b[start:pos]...)
			return dst, pos + 1, true
		}
		if c == '\\' {
			dst = append(dst, b[start:pos]...)
			pos++
			if pos >= end {
				return nil, pos, false
			}
			switch b[pos] {
			case '"', '\\', '/':
				dst = append(dst, b[pos])
				pos++
			case 'b':
				dst = append(dst, '\b')
				pos++
			case 'f':
				dst = append(dst, '\f')
				pos++
			case 'n':
				dst = append(dst, '\n')
				pos++
			case 'r':
				dst = append(dst, '\r')
				pos++
			case 't':
				dst = append(dst, '\t')
				pos++
			case 'u':
				if pos+5 > end {
					return nil, pos, false
				}
				r1, err := strconv.ParseUint(string(b[pos+1:pos+5]), 16, 32)
				if err != nil {
					return nil, pos, false
				}
				pos += 5
				r := rune(r1)
				if r >= 0xd800 && r <= 0xdbff && pos+6 <= end && b[pos] == '\\' && b[pos+1] == 'u' {
					r2, err := strconv.ParseUint(string(b[pos+2:pos+6]), 16, 32)
					if err == nil && r2 >= 0xdc00 && r2 <= 0xdfff {
						r = 0x10000 + ((r-0xd800)<<10 | (rune(r2) - 0xdc00))
						pos += 6
					}
				}
				dst = utf8.AppendRune(dst, r)
			default:
				return nil, pos, false
			}
			start = pos
			continue
		}
		pos++
	}
	return nil, pos, false
}

func findJSONSection(data []byte, key string, openCh, closeCh byte) (int, int, bool) {
	needle := []byte(key)
	idx := bytes.Index(data, needle)
	if idx < 0 {
		return 0, 0, false
	}
	pos := skipWS(data, idx+len(needle), len(data))
	if pos >= len(data) || data[pos] != ':' {
		return 0, 0, false
	}
	pos = skipWS(data, pos+1, len(data))
	if pos >= len(data) || data[pos] != openCh {
		return 0, 0, false
	}
	start := pos
	depth := 0
	inStr := false
	for pos < len(data) {
		c := data[pos]
		if inStr {
			if c == '\\' {
				pos += 2
				continue
			}
			if c == '"' {
				inStr = false
			}
			pos++
			continue
		}
		switch c {
		case '"':
			inStr = true
		case openCh:
			depth++
		case closeCh:
			depth--
			if depth == 0 {
				return start, pos + 1, true
			}
		}
		pos++
	}
	return 0, 0, false
}

// loadTokenizerJSON is the fallback path for unexpected formatting variants.
func loadTokenizerJSON(data []byte) (*tokenizer, error) {
	var spec struct {
		Added []addedToken `json:"added_tokens"`
		Model struct {
			Vocab  map[string]int
			Merges [][2]string
		}
	}
	if err := json.Unmarshal(data, &spec); err != nil {
		return nil, errTokenizer
	}
	vocab := spec.Model.Vocab
	if len(vocab) != 256000 || len(spec.Model.Merges) != 580604 {
		return nil, errTokenizer
	}
	t := &tokenizer{
		bos: vocab["<bos>"], eos: vocab["<eos>"], space: vocab["▁"],
		characters: make(map[rune]int),
		merges:     newMergeTable(len(spec.Model.Merges)),
	}
	for i := range t.ascii {
		t.ascii[i] = -1
	}
	for literal, id := range vocab {
		t.maxBytes = max(t.maxBytes, len(literal))
		if r, n := utf8.DecodeRuneInString(literal); n == len(literal) {
			if r < 128 {
				t.ascii[r] = int32(id)
			}
			t.characters[r] = id
		}
	}
	for i := range t.fallback {
		id, ok := vocab[fmt.Sprintf("<0x%02X>", i)]
		if !ok && i < utf8.RuneSelf {
			id, ok = t.characters[rune(i)]
		}
		if !ok {
			return nil, errTokenizer
		}
		t.fallback[i] = id
	}
	for _, a := range spec.Added {
		if a.Content == "" {
			return nil, errTokenizer
		}
		b := a.Content[0]
		t.added[b] = append(t.added[b], a)
	}
	for _, group := range t.added {
		slices.SortFunc(group, func(a, b addedToken) int { return len(b.Content) - len(a.Content) })
	}
	for rank, m := range spec.Model.Merges {
		l, left := vocab[m[0]]
		r, right := vocab[m[1]]
		id, combined := vocab[m[0]+m[1]]
		if !left || !right || !combined {
			continue
		}
		t.merges.insertIfAbsent(uint32(l), uint32(r), uint32(rank), uint32(id))
	}
	return t, nil
}

// encode returns nil as soon as the token budget is exhausted. A partially
// encoded sequence must never reach the model.
func (t *tokenizer) encode(text string, limit int) []token {
	out := make([]token, 1, min(limit, len(text)/3+8))
	out[0].id = t.bos
	start := 0
	for i := 0; i < len(text); {
		match := false
		for _, a := range t.added[text[i]] {
			if !strings.HasPrefix(text[i:], a.Content) {
				continue
			}
			left := i
			if a.LStrip {
				for left > start {
					r, n := utf8.DecodeLastRuneInString(text[start:left])
					if !unicode.IsSpace(r) {
						break
					}
					left -= n
				}
			}
			out = t.segment(out, text, start, left, limit)
			if out == nil || len(out)+2 > limit {
				return nil
			}
			i += len(a.Content)
			out = append(out, token{a.ID, left, i})
			start = i
			match = true
			break
		}
		if !match {
			i++
		}
	}
	out = t.segment(out, text, start, len(text), limit)
	if out == nil || len(out) >= limit {
		return nil
	}
	return append(out, token{id: t.eos})
}

func (t *tokenizer) segment(out []token, text string, start, end, limit int) []token {
	piece := len(out)
	for off, r := range text[start:end] {
		i := start + off
		j := i + utf8.RuneLen(r)
		if r == ' ' || r == '▁' {
			out = t.mergePiece(out, piece)
			if len(out) >= limit {
				return nil
			}
			piece = len(out)
			out = append(out, token{t.space, i, j})
			continue
		}
		if off == 0 {
			// The synthetic leading metaspace overlaps the first character.
			out = append(out, token{t.space, i, j})
		}
		if r < 128 {
			if id := t.ascii[r]; id >= 0 {
				out = append(out, token{int(id), i, j})
			} else {
				out = append(out, token{t.fallback[byte(r)], i, j})
			}
		} else if id, ok := t.characters[r]; ok {
			out = append(out, token{id, i, j})
		} else {
			for k := i; k < j; k++ {
				out = append(out, token{t.fallback[text[k]], i, j})
			}
		}
	}
	return t.mergePiece(out, piece)
}

func (t *tokenizer) lookup(a, b token) (merge, bool) {
	return t.merges.lookup(uint32(a.id), uint32(b.id))
}

// The common short piece needs no extra storage. A long word uses a priority
// queue so unbroken logs and encoded data cannot cause quadratic work.
func (t *tokenizer) mergePiece(out []token, start int) []token {
	p := out[start:]
	if len(p) > 24 {
		return out[:start+t.mergeLong(p)]
	}
	for len(p) > 1 {
		best := merge{rank: ^uint32(0)}
		pos := -1
		for i := 0; i+1 < len(p); i++ {
			if m, ok := t.lookup(p[i], p[i+1]); ok && m.rank < best.rank {
				pos, best = i, m
			}
		}
		if pos < 0 {
			break
		}
		p[pos].id = int(best.id)
		p[pos].end = p[pos+1].end
		copy(p[pos+1:], p[pos+2:])
		p = p[:len(p)-1]
	}
	return out[:start+len(p)]
}

type candidate struct{ rank, pos uint32 }
type candidates []candidate

func (q candidates) Len() int { return len(q) }
func (q candidates) Less(i, j int) bool {
	return q[i].rank < q[j].rank || q[i].rank == q[j].rank && q[i].pos < q[j].pos
}
func (q candidates) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *candidates) Push(x any)   { *q = append(*q, x.(candidate)) }
func (q *candidates) Pop() any {
	n := len(*q) - 1
	x := (*q)[n]
	*q = (*q)[:n]
	return x
}

func (t *tokenizer) mergeLong(p []token) int {
	type link struct{ prev, next int }
	links := make([]link, len(p))
	q := make(candidates, 0, len(p))
	for i := range p {
		links[i] = link{i - 1, i + 1}
		if i > 0 {
			if m, ok := t.lookup(p[i-1], p[i]); ok {
				q = append(q, candidate{m.rank, uint32(i - 1)})
			}
		}
	}
	heap.Init(&q)
	for len(q) > 0 {
		c := heap.Pop(&q).(candidate)
		i := int(c.pos)
		j := links[i].next
		if j >= len(p) {
			continue
		}
		// Adjacent merges can invalidate an entry. Each rank uniquely
		// identifies a pair, so stale entries are cheap to discard.
		m, ok := t.lookup(p[i], p[j])
		if !ok || m.rank != c.rank {
			continue
		}
		p[i].id = int(m.id)
		p[i].end = p[j].end
		next := links[j].next
		links[j].next = len(p)
		links[i].next = next
		if next < len(p) {
			links[next].prev = i
			if n, ok := t.lookup(p[i], p[next]); ok {
				heap.Push(&q, candidate{n.rank, uint32(i)})
			}
		}
		if prev := links[i].prev; prev >= 0 {
			if n, ok := t.lookup(p[prev], p[i]); ok {
				heap.Push(&q, candidate{n.rank, uint32(prev)})
			}
		}
	}
	count := 0
	for i := 0; i < len(p); i = links[i].next {
		p[count] = p[i]
		count++
	}
	return count
}
