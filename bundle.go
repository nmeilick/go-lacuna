package lacuna

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sync"

	"github.com/nmeilick/go-lacuna/internal/detect"
	"github.com/nmeilick/go-lacuna/internal/encoder"
)

// Bundle points to an unpacked Lacuna v10 INT8 model. No files are downloaded.
type Bundle struct{ Dir string }

// BundleFile describes one verified artifact required by the pinned v10 bundle.
type BundleFile struct {
	Name   string
	Size   int64
	SHA256 string
}

// PinnedRevision is the Hugging Face commit of leverage-computer/lacuna whose
// Apache-2.0 v10 INT8 export this module verifies and loads.
const PinnedRevision = "5ccff5f027bee385a69e8e69bc3ff27b5e820b22"

var pinnedFiles = [3]BundleFile{
	{Name: "tokenizer.json", Size: 13718451, SHA256: "a64cd4dea330ad4d2b6b9d5189b78403163484389845fabce4c173b1232e08bf"},
	{Name: "crf_params.json", Size: 10310, SHA256: "844f08060ca70b21c5aac2d88042bef7aaeb9a2ed9876da32bded82a5b55828e"},
	{Name: "model_int8.onnx", Size: 323316595, SHA256: "cc38f37228f4368bcdeb5c03484c857448d000b30253ee70bf8e97713dca5b9c"},
}

// PinnedFiles returns the exact file names, byte sizes, and SHA-256 digests
// required in Bundle.Dir.
func PinnedFiles() []BundleFile {
	out := make([]BundleFile, len(pinnedFiles))
	copy(out, pinnedFiles[:])
	return out
}

// ErrBundle indicates a missing, unreadable, unsupported or corrupt model.
var ErrBundle = errors.New("lacuna: cannot open verified v10 INT8 bundle")

// Verify checks that b.Dir contains every pinned v10 file with the exact
// expected byte size and SHA-256 digest without loading the model into memory.
func (b Bundle) Verify(ctx context.Context) error {
	if b.Dir == "" {
		return ErrInvalid
	}
	for _, spec := range pinnedFiles {
		if err := b.verifyFile(ctx, spec); err != nil {
			return err
		}
	}
	return nil
}

func (b Bundle) verifyFile(ctx context.Context, spec BundleFile) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	path := filepath.Join(b.Dir, spec.Name)
	st, err := os.Lstat(path)
	if err != nil || !st.Mode().IsRegular() || st.Size() != spec.Size {
		return ErrBundle
	}
	f, err := os.Open(path)
	if err != nil {
		return ErrBundle
	}
	defer f.Close()
	h := sha256.New()
	buf := make([]byte, 1<<20)
	var total int64
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, rerr := f.Read(buf)
		if n > 0 {
			total += int64(n)
			if total > spec.Size {
				return ErrBundle
			}
			h.Write(buf[:n])
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return ErrBundle
		}
	}
	if total != spec.Size || hex.EncodeToString(h.Sum(nil)) != spec.SHA256 {
		return ErrBundle
	}
	return nil
}

// Read and verify the same bytes consumed by the engine. A manifest stored
// beside the weights cannot attest to the identity of those weights.
func (b Bundle) read(ctx context.Context, spec BundleFile) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	path := filepath.Join(b.Dir, spec.Name)
	st, err := os.Lstat(path)
	if err != nil || !st.Mode().IsRegular() || st.Size() != spec.Size {
		return nil, ErrBundle
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, ErrBundle
	}
	defer f.Close()
	h := sha256.New()
	data := make([]byte, int(spec.Size))
	for left := data; len(left) > 0; {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		chunk := left[:min(len(left), 1<<20)]
		if _, err := io.ReadFull(f, chunk); err != nil {
			return nil, ErrBundle
		}
		h.Write(chunk)
		left = left[len(chunk):]
	}
	if hex.EncodeToString(h.Sum(nil)) != spec.SHA256 {
		return nil, ErrBundle
	}
	return data, nil
}

// Open verifies and loads a fixed generation of the local model. Call Close
// to cancel running analyses and end all scopes when retiring this engine.
func Open(ctx context.Context, b Bundle, l Limits) (*Engine, error) {
	if b.Dir == "" {
		return nil, ErrInvalid
	}
	if err := l.defaults(); err != nil {
		return nil, err
	}

	// Read and compile tokenizer+CRF concurrently with reading and verifying the
	// 323 MB ONNX graph so tokenizer compilation is hidden behind model I/O.
	var (
		d        *detect.Detector
		dErr     error
		graph    []byte
		graphErr error
		wg       sync.WaitGroup
	)
	wg.Add(1)
	go func() {
		defer wg.Done()
		tokenizer, err := b.read(ctx, pinnedFiles[0])
		if err != nil {
			dErr = err
			return
		}
		crf, err := b.read(ctx, pinnedFiles[1])
		if err != nil {
			dErr = err
			return
		}
		d, err = detect.Open(tokenizer, crf)
		if err != nil {
			dErr = ErrBundle
		}
	}()

	graph, graphErr = b.read(ctx, pinnedFiles[2])
	wg.Wait()
	if dErr != nil {
		return nil, dErr
	}
	if graphErr != nil {
		return nil, graphErr
	}

	m, err := encoder.Open(ctx, graph)
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if err != nil {
		return nil, ErrBundle
	}
	return newEngine(l, d, m), nil
}
