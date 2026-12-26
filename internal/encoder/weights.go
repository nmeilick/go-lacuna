package encoder

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/nmeilick/go-lacuna/internal/matrix"
)

var errWeights = errors.New("lacuna: invalid encoder weights")

// Open builds the fixed v10 inference graph from a verified model_int8.onnx.
// The bundle reader authenticates the complete file before calling Open. Names,
// shapes and operator choices below belong to that specific export.
func Open(ctx context.Context, data []byte) (*Model, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	t, err := readTensors(data)
	if err != nil {
		return nil, err
	}
	const emb = "core.encoder.embeddings.tok_embeddings.weight"
	embScale := t.floats(emb+"_scale", 1)[0]
	embZero := int(t.bytes(emb+"_zero_point", 1)[0])
	m := &Model{
		embedding: append([]byte(nil), t.bytes(emb+"_quantized", vocab*hidden)...),
		initial:   norm{gain: t.floats("core.encoder.embeddings.norm.weight", hidden)},
		final:     norm{gain: t.floats("core.encoder.final_norm.weight", hidden)},
	}
	if t.err != nil {
		return nil, t.err
	}
	for b := range 256 {
		m.embLUT[b] = float32(b-embZero) * embScale
	}
	// Pack all 22 independent layers in parallel across available cores.
	var firstErr atomic.Pointer[error]
	var wg sync.WaitGroup
	workers := min(len(m.layers), matrix.DefaultWorkers())
	var nextLayer atomic.Int32
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for {
				i := int(nextLayer.Add(1) - 1)
				if i >= len(m.layers) || ctx.Err() != nil || firstErr.Load() != nil {
					return
				}
				lt := &tensors{raw: t.raw}
				base := 4417 + i*25
				name := "core.encoder.layers." + strconv.Itoa(i)
				p := &m.layers[i]
				if i != 0 {
					p.attnNorm.gain = lt.floats(name+".attn_norm.weight", hidden)
				}
				p.mlpNorm.gain = lt.floats(name+".mlp_norm.weight", hidden)
				p.qkv = lt.linear(matmul(base), hidden, 3*hidden)
				p.attn = lt.linear(matmul(base+22), hidden, hidden)
				p.up = lt.linear(matmul(base+23), hidden, 2*intermediate)
				p.down = lt.linear(matmul(base+24), intermediate, hidden)
				if lt.err != nil {
					e := lt.err
					firstErr.CompareAndSwap(nil, &e)
					return
				}
			}
		}()
	}
	m.heads = t.loadHeads()
	m.initRotation()
	wg.Wait()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if ep := firstErr.Load(); ep != nil {
		return nil, *ep
	}
	if t.err != nil {
		return nil, t.err
	}
	return m, nil
}

func matmul(id int) string { return "onnx::MatMul_" + strconv.Itoa(id) }

func (t *tensors) linear(name string, in, out int) *matrix.Matrix {
	if raw, ok := t.raw[name]; ok {
		if len(raw) != 4*in*out {
			t.err = errWeights
			return nil
		}
		return matrix.FloatBytes(in, out, raw)
	}
	w := t.bytes(name+"_quantized", in*out)
	scales := t.floats(name+"_scale", out)
	// The export uses symmetric, per-output-channel signed weights.
	for _, z := range t.bytes(name+"_zero_point", out) {
		if z != 0 {
			t.err = errWeights
			return nil
		}
	}
	if t.err != nil {
		return nil
	}
	// Pack directly from authenticated ONNX bytes without copying 108 MB into []int8 first.
	return matrix.Int8Bytes(in, out, w, scales)
}

type tensors struct {
	raw map[string][]byte
	err error
}

// A missing parameter invalidates the entire model. Supply zeroed storage
// while constructing the current block so scalar accesses remain safe.
func (t *tensors) bytes(name string, n int) []byte {
	data := t.raw[name]
	if len(data) != n {
		t.err = errWeights
		return make([]byte, n)
	}
	return data
}

func (t *tensors) floats(name string, n int) []float32 {
	b := t.bytes(name, 4*n)
	out := make([]float32, n)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

// Only the ONNX ModelProto.graph.initializer fields are needed. Execution
// never interprets graph nodes, operators, paths or executable contents.
func readTensors(data []byte) (*tensors, error) {
	t := &tensors{raw: make(map[string][]byte, 343)}
	model := fields(data)
	for len(model) > 0 {
		num, graph := model.next()
		if num != 7 {
			continue
		}
		for len(graph) > 0 {
			num, tensor := graph.next()
			if num != 5 {
				continue
			}
			var name string
			var value []byte
			for len(tensor) > 0 {
				key, v := tensor.next()
				switch key {
				case 4, 5, 9: // packed float_data, packed int32_data, raw_data
					value = v
				case 8:
					name = string(v)
				}
			}
			if name == "" || value == nil || t.raw[name] != nil {
				return nil, errWeights
			}
			t.raw[name] = value
		}
	}
	if len(t.raw) != 343 {
		return nil, errWeights
	}
	return t, nil
}

type fields []byte

// next skips scalar protobuf fields and returns a view of byte fields.
func (f *fields) next() (int, fields) {
	b := *f
	*f = nil
	key, n := binary.Uvarint(b)
	if n <= 0 || key < 8 {
		return 0, nil
	}
	b = b[n:]
	var size uint64
	switch key & 7 {
	case 0:
		_, n = binary.Uvarint(b)
		if n <= 0 {
			return 0, nil
		}
		size = uint64(n)
	case 1:
		size = 8
	case 2:
		size, n = binary.Uvarint(b)
		if n <= 0 {
			return 0, nil
		}
		b = b[n:]
	case 5:
		size = 4
	default:
		return 0, nil
	}
	if size > uint64(len(b)) {
		return 0, nil
	}
	*f = b[size:]
	if key&7 != 2 {
		return 0, nil
	}
	return int(key >> 3), b[:size:size]
}
