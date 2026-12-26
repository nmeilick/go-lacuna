# go-lacuna

Independent Go CPU inference engine and CLI for the [Lacuna](https://github.com/leverage-computer/lacuna) v10 secret-detection model created by Leverage Computer.

`go-lacuna` reads the pinned Lacuna v10 INT8 export directly in Go and runs the BPE tokenizer, 22-layer mmBERT encoder, UTF-8 byte Char-CNN, CRF decoder, and byte-boundary head in-process with zero Python, CGO, or ONNX Runtime dependency. This project is not affiliated with or endorsed by Leverage Computer. Model weights are not included in this repository; users fetch the Apache-2.0 v10 files directly from Hugging Face (either manually or via `go-lacuna model download`).

## Quick start (CLI)

Requires Go 1.26 or newer (static `CGO_ENABLED=0` binary):

```sh
go install github.com/nmeilick/go-lacuna/cmd/go-lacuna@latest
go-lacuna model download
```

`go-lacuna model download` fetches the three pinned files from the [Apache-2.0 Lacuna v10 release](https://huggingface.co/leverage-computer/lacuna/tree/5ccff5f027bee385a69e8e69bc3ff27b5e820b22) into `$XDG_DATA_HOME/go-lacuna/models/v10` (default `~/.local/share/go-lacuna/models/v10`), verifies every exact byte size and SHA-256 checksum before committing files atomically, and skips files that are already verified.

Scan or redact files and streams:

```sh
# Check files or stdin (exit 0 clean, exit 1 finding, exit 2 error; raw secrets are never printed)
go-lacuna scan ./app.log
git diff | go-lacuna scan --context "$ git diff"
go-lacuna -j scan ./app.log

# Redact to stdout with default "[REDACTED]" or custom label/numbered masks
cat ./app.log | go-lacuna redact
go-lacuna redact --mask-style labeled ./app.log
go-lacuna redact --mask-style numbered --mask-open '<REDACTED_' --mask-close '>' ./app.log

# Preview or apply atomic in-place redaction
go-lacuna redact --in-place --dry-run ./app.log
go-lacuna redact --in-place ./app.log

# Persistent warm NDJSON worker (loads model once, serves millisecond scans)
printf '{"id":1,"text":"Password for backup server: example","redact":true}\n' | go-lacuna serve
```

## CLI reference

Root flags apply globally and **must appear before the command name**; command-local flags appear after it (for example `go-lacuna -j -w 4 scan --context "deploy" ./out.log`).

### Commands

| Command | Purpose |
| --- | --- |
| `scan [file...]` | Analyze files, stdin (`-`), or `--text` for secrets without modifying files. |
| `redact [file...]` | Permanently mask secrets to stdout or atomically rewrite files (`--in-place`, `--dry-run`, `--check`). |
| `serve` | Run a persistent warm NDJSON worker over stdin/stdout (`--concurrency 1..64`). |
| `model download` (`update`) | Download or repair the pinned v10 INT8 model files with SHA-256 verification (`--dir`, `--base-url`, `--force`, `--dry-run`). |
| `model verify` | Verify sizes and SHA-256 digests of a local bundle (`--load` also opens the engine). |
| `model info` | Print pinned revision, checksums, CPU architecture, active SIMD tier, and supported tiers. |
| `model labels` (`ls`) | List the 10 Lacuna v10 detection categories. |
| `test suite <reference.jsonl>` | Evaluate a JSONL reference dataset against one or all supported SIMD tiers (`--all-tiers`, `--include-scalar`). |
| `test bench` | Run warm single- and multi-caller latency benchmarks (`--iterations`, `--concurrent`, `--all-tiers`, `--input`). |
| `config path\|show\|init\|validate\|edit` | Inspect, bootstrap (`--yes`), validate, or edit the TOML config file. |
| `version` | Print embedded version, commit, build date, and Go runtime. |

### Global flags, environment, and configuration

Precedence is strict: **CLI flag > `LACUNA_*` environment variable > user TOML config > system TOML config > built-in defaults**.

| Root flag | Env var | Config key | Default | Description |
| --- | --- | --- | --- | --- |
| `-c`, `--config` | `LACUNA_CONFIG` | — | `$XDG_CONFIG_HOME/go-lacuna/config.toml` | Alternate TOML config file (falls back to `/etc/go-lacuna/config.toml`). |
| `-m`, `--model` | `LACUNA_MODEL_DIR` | `model_dir` | `$XDG_DATA_HOME/go-lacuna/models/v10` | Local directory containing the three verified v10 files. |
| `-w`, `--workers` | `LACUNA_WORKERS` | `workers` | `0` (physical CPUs, max 32) | Intra-op worker thread count. |
| `--tier` | — | `tier` | `auto` | Override CPU SIMD tier (`avx512-vnni`, `avx-vnni`, `avx2`, `arm64-i8mm`, `arm64-dotprod`, `arm64-neon`, `scalar`). |
| `-j`, `--json` | — | — | `false` | Emit structured indented JSON objects to stdout. |
| `-v`, `--verbose` | — | — | `0` | Increase stderr diagnostics (`-v`, `-vv`). |
| `-q`, `--quiet` | — | — | `false` | Suppress non-essential stderr diagnostics. |
| `--color` | `LACUNA_COLOR` | `color` | `auto` | Color mode (`auto`, `always`, `never`; respects `NO_COLOR` and `TERM=dumb`). |

Exit codes: `0` clean/success, `1` finding detected / rejected / suite mismatch, `2` usage or runtime error, `130` interrupted (`SIGINT`/`SIGTERM`).

### Warm `serve` NDJSON protocol

Send one JSON object per line on stdin and read one compact JSON object per line on stdout:

```json
{"id": 1, "text": "...", "context": "$ git diff", "redact": true, "mask_style": "labeled", "mask_open": "[", "mask_close": "]"}
```

Response fields: `id` (echoed), `action` (`"allow"`, `"redact"`, or `"reject"`), `unlocated` (bool), `findings` (`label`, `start`, `end`, `rune_start`, `rune_end`, `confidence`, `action`, emitted when `redact` is false), `text` (emitted when `redact` is true and not rejected, including empty strings), and `error` (present on per-request parse, policy, or engine errors).

## Go library usage

```sh
go get github.com/nmeilick/go-lacuna
```

Library code never downloads weights. Point `Bundle.Dir` to a trusted local directory containing the three verified v10 files.

### Basic protection

Open one `*lacuna.Engine` at startup (weights are immutable and shared safely across goroutines) and one `*lacuna.Scope` per conversation or isolated workflow.

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"log"

	lacuna "github.com/nmeilick/go-lacuna"
)

func main() {
	ctx := context.Background()
	engine, err := lacuna.Open(ctx, lacuna.Bundle{Dir: "/path/to/lacuna-v10"}, lacuna.Limits{})
	if err != nil {
		log.Fatal(err)
	}
	defer engine.Close(ctx)

	scope, err := engine.NewScope()
	if err != nil {
		log.Fatal(err)
	}
	defer scope.Close()

	out, err := scope.Protect(ctx, []lacuna.Unit{{Text: text}}, lacuna.Rules{
		Decide: func(_ int, span lacuna.Span) lacuna.Action {
			if span.Label == "PRIVATE_KEY_MATERIAL" {
				return lacuna.Reject
			}
			return lacuna.Mask
		},
	})
	var refusal *lacuna.Rejected
	if errors.As(err, &refusal) {
		fmt.Printf("blocked units=%v reason=%d complete=%t\n", refusal.Units, refusal.Reason, refusal.Complete)
		return
	}
	if err != nil {
		log.Fatal(err)
	}
	defer out.Close()
	fmt.Println(out.Texts()[0])
}
```

### Custom permanent masks

When `Rules.Mask` is nil, `Protect` replaces secrets with `lacuna.Marker` (`"[REDACTED]"`). Supply a built-in helper or any custom `lacuna.MaskFunc` callback:

```go
// Static string
rules := lacuna.Rules{Mask: lacuna.StaticMask("***")}

// Labeled tag: "[CLOUD_KEY]", "[GENERIC_PASSWORD_SECRET]", ...
rules = lacuna.Rules{Mask: lacuna.LabeledMask("[", "]")}

// Stateless numbered tag: "<REDACTED_CLOUD_KEY_1>", "<REDACTED_GENERIC_PASSWORD_SECRET_2>", ...
rules = lacuna.Rules{Mask: lacuna.NumberedMask("<REDACTED_", "_", ">")}

// Full callback with unit, offsets, merged spans, replacement indices, field origin, and fallback status
rules = lacuna.Rules{
	Mask: func(e lacuna.MaskEvent) string {
		if e.Fallback {
			return fmt.Sprintf("[MASKED:%s]", e.Label("SECRET"))
		}
		return fmt.Sprintf("<%s#%d>", e.Label("SECRET"), e.UnitIndex+1)
	},
}
```

Returning `""` from `MaskFunc` falls back to `lacuna.Marker`. Returning invalid UTF-8, a NUL byte, or more than 256 bytes fails the call atomically with `lacuna.ErrInvalid`. Built-in mask constructors are stateless and safe to share across concurrent `Protect` calls.

### Reversible vault placeholders

When a private UI needs to restore an authorized sensitive field from a trusted source adapter, pass `Rules.Exchange` and optionally customize placeholder delimiters and the denial fallback mask via `Exchange.Format`:

```go
out, err := scope.Protect(ctx, units, lacuna.Rules{
	Decide: func(_ int, _ lacuna.Span) lacuna.Action { return lacuna.Reference },
	Exchange: &lacuna.Exchange{
		Attempt: attemptID,
		Fields:  trustedFields,
		Format: lacuna.TokenFormat{
			Prefix:     "«ref:",      // default: "[LACUNA_"
			Suffix:     "»",          // default: "]"
			DeniedMask: "«redacted»", // default: "[REDACTED]"
		},
	},
})
```

A reference is issued only when a finding's boundaries match a declared `Field` exactly; overlaps or missing grants fall back to permanent masking (`MaskEvent.Fallback == true`). `out.Vault().Resolve(ctx, reply, authorize)` consumes the vault once, checks current viewer authorization per non-repeated token, masks denied or repeated occurrences with `DeniedMask`, and returns inert `Literal` / `Revealed` parts.

### Combining detectors with `reference`

When combining `Scope.Analyze` with your own regex or structured detectors, use `github.com/nmeilick/go-lacuna/reference` to issue deterministic opaque tokens and bind them to exact nested JSON locations. Token syntax is fully configurable via `reference.NewScheme`:

```go
scheme, err := reference.NewScheme(reference.Config{
	Open:       "«",
	Tag:        "myapp-ref",
	Close:      "»",
	RefuseTags: []string{"myapp-redacted"},
})
issuer := scheme.NewIssuer()
token, err := issuer.Name([]byte(conversationID), []byte(fieldRevision), []byte(secretBytes))

// Restore in one non-recursive pass, refusing damaged prefixes or refused mask tags:
restored, err := scheme.Restore(replyText, maxBytes, lookup)
```

Package-level functions (`reference.NewIssuer`, `reference.Valid`, `reference.Contains`, `reference.Restore`, `reference.Decode`) use `reference.DefaultScheme()` (`«ref:<32-hex>»`, refusing `«redacted`).

## Agent and integration reference

Concise contract for developers and coding agents integrating `go-lacuna`:

- **Packages**:
  - `github.com/nmeilick/go-lacuna` — engine lifecycle, scoped caching, dynamic batching, `Analyze`, `Protect`, `Vault`, mask/token customization, `Bundle.Verify`, `PinnedFiles`.
  - `github.com/nmeilick/go-lacuna/labels` — zero-dependency list and validator for the 10 v10 categories (usable in config validators without linking the encoder).
  - `github.com/nmeilick/go-lacuna/reference` — configurable opaque reference schemes (`Scheme`, `Issuer`, `Restore`) and nested JSON location projection (`Binding`, `ProjectJSON`).
  - `github.com/nmeilick/go-lacuna/lacunacli` — embed the CLI with `lacunacli.Run("myapp lacuna", args, os.Stdin, os.Stdout, os.Stderr)`.
    Pass only the arguments after the command path and return its exit code. The name changes help and hints.
    Both entry points share model files, TOML configuration and `LACUNA_*` settings.
    Use `lacunacli.Complete(args)` for shell completion, with the current word last (empty after a space).
  - `github.com/nmeilick/go-lacuna/cmd/go-lacuna` — standalone Cobra CLI binary.
- **Categories (`labels.Order()`)**: `CLOUD_KEY`, `AI_API_KEY`, `PAYMENT_SAAS_KEY`, `DEV_CICD_TOKEN`, `DB_CONNECTION_URI`, `PRIVATE_KEY_MATERIAL`, `AUTH_BEARER_JWT`, `SIGNING_APP_SECRET`, `GENERIC_PASSWORD_SECRET`, `WEB_PII_SENSITIVE` (`labels.WebPII`).
- **Offsets**: `lacuna.Span.Start` and `lacuna.Span.End` are **half-open UTF-8 byte offsets** into `Unit.Text`. CLI JSON findings include both byte offsets (`start`, `end`) and Unicode character offsets (`rune_start`, `rune_end`). Reference suites (`reference.jsonl`) use Unicode character offsets.
- **Concurrency & lifecycle**: Share one `*lacuna.Engine` across goroutines; concurrent `Analyze` / `Protect` calls coalesce into ragged batches automatically. Keep one `*lacuna.Scope` per verified conversation/workflow (cached evidence expires after 10 idle minutes, LRU eviction, or `Scope.Close()`). Never mutate `[]Unit` during a call. Always close `Protected` and `Scope` when finished, and call `Engine.Close(ctx)` on shutdown.
- **Error sentinels**: `ErrBundle` (missing/corrupt model files), `ErrInvalid` (invalid UTF-8, config, or mask output), `ErrLimit` (`MaxUnits=4096`, `MaxInputBytes=16 MiB`, vault/field limits), `ErrBusy` (queue or vault slot full), `ErrClosed` (engine/scope/vault closed), `ErrInference` (incomplete or non-finite inference), and `*Rejected` (`PolicyDenied` and/or `MissingRange`).
- **Pure-Go builds**: pass `-tags purego` to disable all assembly kernels and run the portable Go backend on any target.

## Hardware acceleration and benchmarks

`go-lacuna` selects the highest SIMD tier supported by the host CPU at startup:

- **x86-64 (`amd64`)**: AVX-512 VNNI (AMD Zen 4/5, Intel Xeon) -> Intel AVX-VNNI (12th–14th Gen, Core Ultra) -> AVX2+FMA -> portable Go.
- **ARM64 (`arm64`)**: NEON + I8MM (`USDOT`) -> NEON + DotProd (`SDOT`) -> NEON -> portable Go.
- **Other architectures or `-tags purego`**: portable Go.

Warm latencies measured on AMD Ryzen AI Max+ 395 (Go 1.27, identical Lacuna v10 INT8 weights, median of 7 runs):

| Workload | Original Lacuna 1.4.0 (1 CPU) | go-lacuna AVX-512 (1 CPU) | Original Lacuna 1.4.0 (multi-CPU) | go-lacuna AVX-512 (multi-CPU) | go-lacuna AVX2 (multi-CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short prose | 11.34 ms | 7.44 ms (1.52×) | 6.74 ms | 3.56 ms (1.90×) | 4.72 ms |
| 128 tokens | 45.44 ms | 35.01 ms (1.30×) | 28.98 ms | 8.37 ms (3.46×) | 19.74 ms |
| 256 tokens | 95.95 ms | 73.40 ms (1.31×) | 31.91 ms | 16.14 ms (1.98×) | 35.61 ms |
| 512 tokens | 231.81 ms | 156.92 ms (1.48×) | 80.32 ms | 31.94 ms (2.52×) | 67.51 ms |
| 4.8 KB log | 1,623.76 ms | 182.16 ms (8.91×) | 264.68 ms | 33.92 ms (7.80×) | 75.24 ms |
| 32 concurrent short callers | — | — | — | 34.20 ms total (936 req/s) | — |

Reproduce on your own hardware with `go-lacuna test bench` (or `go-lacuna -w 1 test bench` for single-CPU).

## Limitations and security boundaries

- **Pinned model generation**: `Open` verifies exact file sizes and SHA-256 digests for Lacuna v10 INT8 (`PinnedRevision = 5ccff5f027bee385a69e8e69bc3ff27b5e820b22`). Other checkpoints are rejected with `ErrBundle`.
- **Probabilistic detection**: neural secret detection can miss unfamiliar passwords (especially short, Unicode, or punctuation-heavy strings) or split boundaries across windows. Keep deterministic checks for known secrets and cover trusted sensitive fields via `Exchange.Fields`. Never use detection alone to authorize access.
- **No partial output on failure**: timeouts, cancellations, invalid UTF-8, unlocated warnings, or non-finite inference results return an error with no sendable partial projection.

## Development and testing

```sh
make check                                      # gofmt, amd64 + arm64 vet, unit tests, purego tests
make build                                      # static ./bin/go-lacuna binary
LACUNA_MODEL_DIR=/path/to/v10 go test -race ./...
LACUNA_MODEL_DIR=/path/to/v10 LACUNA_REFERENCE=/path/to/reference.jsonl go test ./...
LACUNA_MODEL_DIR=/path/to/v10 go test -bench BenchmarkScan -benchmem .
```

## Credits and license

- **Original model and reference project**: [Lacuna](https://github.com/leverage-computer/lacuna) by Leverage Computer; pinned v10 INT8 weights are published on [Hugging Face](https://huggingface.co/leverage-computer/lacuna/tree/5ccff5f027bee385a69e8e69bc3ff27b5e820b22) under the Apache License 2.0.
- **`go-lacuna` source code**: licensed under the [Apache License 2.0](LICENSE).
