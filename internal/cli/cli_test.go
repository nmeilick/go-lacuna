package cli

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	lacuna "github.com/nmeilick/go-lacuna"
	"github.com/nmeilick/go-lacuna/labels"
)

func runCLI(t *testing.T, env map[string]string, stdin string, args ...string) (int, string, string) {
	t.Helper()
	var out, errBuf bytes.Buffer
	app := NewApp(appName, strings.NewReader(stdin), &out, &errBuf)
	app.SetEnv(func(k string) string {
		if env != nil {
			if v, ok := env[k]; ok {
				return v
			}
		}
		return ""
	})
	code := app.Run(args)
	return code, out.String(), errBuf.String()
}

func TestHelpGroupsCompletionAndParseBypass(t *testing.T) {
	code, out, errOut := runCLI(t, nil, "", "--help")
	if code != exitOK || errOut != "" {
		t.Fatalf("root --help failed: code=%d err=%q", code, errOut)
	}
	for _, want := range []string{"Core Commands:", "Model and Testing:", "Configuration and Utilities:", "scan", "redact", "serve", "model", "test", "config", "version"} {
		if !strings.Contains(out, want) {
			t.Fatalf("root help missing %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "\n  completion ") {
		t.Fatalf("completion command should be hidden from normal help:\n%s", out)
	}

	// --help must succeed even with invalid flags or missing required args.
	code, out, _ = runCLI(t, nil, "", "--bogus-flag", "test", "suite", "--help")
	if code != exitOK || !strings.Contains(out, "reference.jsonl") {
		t.Fatalf("help with invalid flags failed: code=%d out=%q", code, out)
	}

	// Literal "-h" / "--help" passed as a value to a value-taking flag must not hijack help.
	norm := normalizeHelpArgs([]string{"scan", "--text", "-h"})
	if len(norm) != 3 || norm[2] != "-h" {
		t.Fatalf("normalizeHelpArgs hijacked --text value: %v", norm)
	}

	// Invalid root flags must be rejected even on non-config commands like version.
	code, _, errOut = runCLI(t, nil, "", "--workers", "99", "version")
	if code != exitError || !strings.Contains(errOut, "--workers") {
		t.Fatalf("expected --workers validation error on version: code=%d err=%q", code, errOut)
	}
	code, _, errOut = runCLI(t, nil, "", "--tier", "bogus", "version")
	if code != exitError || !strings.Contains(errOut, "--tier") {
		t.Fatalf("expected --tier validation error on version: code=%d err=%q", code, errOut)
	}

	// Verify no persistent flags exist on the root command (cli-ux contract).
	app := NewApp(appName, strings.NewReader(""), &bytes.Buffer{}, &bytes.Buffer{})
	root := app.rootCommand()
	if root.PersistentFlags().HasFlags() {
		t.Fatal("root command must not define persistent flags")
	}
}

func TestVersionAndModelMetadata(t *testing.T) {
	code, out, errOut := runCLI(t, nil, "", "-j", "version")
	if code != exitOK || errOut != "" {
		t.Fatalf("version -j failed: code=%d err=%q", code, errOut)
	}
	var ver map[string]any
	if err := json.Unmarshal([]byte(out), &ver); err != nil {
		t.Fatalf("invalid JSON from version: %v\n%s", err, out)
	}
	if ver["name"] != appName || ver["version"] == "" {
		t.Fatalf("unexpected version payload: %+v", ver)
	}

	code, out, errOut = runCLI(t, nil, "", "-j", "model", "ls")
	if code != exitOK || errOut != "" {
		t.Fatalf("model ls -j failed: code=%d err=%q", code, errOut)
	}
	var lblObj struct {
		Labels []string `json:"labels"`
	}
	if err := json.Unmarshal([]byte(out), &lblObj); err != nil || len(lblObj.Labels) != len(labels.Order()) {
		t.Fatalf("unexpected labels JSON: err=%v got=%+v", err, lblObj)
	}

	code, out, errOut = runCLI(t, nil, "", "-j", "model", "info")
	if code != exitOK || errOut != "" {
		t.Fatalf("model info -j failed: code=%d err=%q", code, errOut)
	}
	var info map[string]any
	if err := json.Unmarshal([]byte(out), &info); err != nil {
		t.Fatalf("invalid model info JSON: %v", err)
	}
	if info["revision"] != lacuna.PinnedRevision {
		t.Fatalf("unexpected revision: %+v", info["revision"])
	}
}

func TestConfigLifecycleAndPrecedence(t *testing.T) {
	tmp := t.TempDir()
	env := map[string]string{
		"XDG_CONFIG_HOME": filepath.Join(tmp, "cfg"),
		"XDG_DATA_HOME":   filepath.Join(tmp, "data"),
		"HOME":            tmp,
	}

	// config path --all
	code, out, _ := runCLI(t, env, "", "config", "path", "--all")
	if code != exitOK || !strings.Contains(out, filepath.Join(tmp, "cfg", appName, "config.toml")) {
		t.Fatalf("config path --all failed: code=%d out=%q", code, out)
	}

	// config init creates file
	code, out, errOut := runCLI(t, env, "", "config", "init")
	if code != exitOK || errOut != "" {
		t.Fatalf("config init failed: code=%d err=%q", code, errOut)
	}
	cfgFile := filepath.Join(tmp, "cfg", appName, "config.toml")
	if _, err := os.Stat(cfgFile); err != nil {
		t.Fatalf("config file not created: %v", err)
	}

	// Second init without --yes fails on non-TTY stdin
	code, _, errOut = runCLI(t, env, "", "config", "init")
	if code == exitOK || !strings.Contains(errOut, "--yes") {
		t.Fatalf("expected overwrite refusal without --yes: code=%d err=%q", code, errOut)
	}

	// Second init with --yes creates backup and overwrites
	code, _, errOut = runCLI(t, env, "", "config", "init", "--yes")
	if code != exitOK || !strings.Contains(errOut, "backup saved") {
		t.Fatalf("config init --yes failed: code=%d err=%q", code, errOut)
	}

	// config validate accepts valid config
	code, _, errOut = runCLI(t, env, "", "config", "validate")
	if code != exitOK || errOut != "" {
		t.Fatalf("config validate failed: code=%d err=%q", code, errOut)
	}

	// Precedence: flag > env > config > default
	customCfg := filepath.Join(tmp, "custom.toml")
	err := os.WriteFile(customCfg, []byte(`
model_dir = "/from/config"
workers = 4
mask_style = "labeled"
color = "never"
`), 0o644)
	if err != nil {
		t.Fatal(err)
	}
	env2 := map[string]string{
		"XDG_CONFIG_HOME":  filepath.Join(tmp, "cfg"),
		"LACUNA_CONFIG":    customCfg,
		"LACUNA_MODEL_DIR": "/from/env",
		"LACUNA_WORKERS":   "6",
	}
	code, out, errOut = runCLI(t, env2, "", "-j", "-w", "2", "config", "show")
	if code != exitOK || errOut != "" {
		t.Fatalf("config show failed: code=%d err=%q", code, errOut)
	}
	var eff map[string]any
	if err := json.Unmarshal([]byte(out), &eff); err != nil {
		t.Fatal(err)
	}
	if eff["model_dir"] != "/from/env" || eff["workers"] != float64(2) || eff["mask_style"] != "labeled" || eff["color"] != "never" {
		t.Fatalf("unexpected precedence result: %+v", eff)
	}

	// Unknown TOML key, overlapping labels, and zero timeout rejected by config validate
	badCfg := filepath.Join(tmp, "bad.toml")
	_ = os.WriteFile(badCfg, []byte("unknown_setting = 123\n"), 0o644)
	code, _, errOut = runCLI(t, env, "", "config", "validate", "--path", badCfg)
	if code == exitOK || !strings.Contains(errOut, "invalid config") {
		t.Fatalf("expected unknown key rejection: code=%d err=%q", code, errOut)
	}
	overlapCfg := filepath.Join(tmp, "overlap.toml")
	_ = os.WriteFile(overlapCfg, []byte("reject_labels = [\"CLOUD_KEY\"]\nallow_labels = [\"CLOUD_KEY\"]\n"), 0o644)
	code, _, errOut = runCLI(t, env, "", "config", "validate", "--path", overlapCfg)
	if code == exitOK || !strings.Contains(errOut, "both reject_labels and allow_labels") {
		t.Fatalf("expected overlapping labels rejection: code=%d err=%q", code, errOut)
	}
	zeroTimeoutCfg := filepath.Join(tmp, "zero.toml")
	_ = os.WriteFile(zeroTimeoutCfg, []byte("timeout = \"0s\"\n"), 0o644)
	code, _, errOut = runCLI(t, env, "", "config", "validate", "--path", zeroTimeoutCfg)
	if code == exitOK || !strings.Contains(errOut, "timeout") {
		t.Fatalf("expected zero timeout rejection: code=%d err=%q", code, errOut)
	}

	// --json rejected on config edit
	code, _, errOut = runCLI(t, env, "", "-j", "config", "edit")
	if code == exitOK || !strings.Contains(errOut, "--json") {
		t.Fatalf("expected --json rejection on config edit: code=%d err=%q", code, errOut)
	}
}

func TestModelDownloadAndVerifyContracts(t *testing.T) {
	tmp := t.TempDir()
	env := map[string]string{"XDG_DATA_HOME": tmp, "XDG_CONFIG_HOME": tmp}

	// model verify on empty dir fails cleanly with hint
	code, out, errOut := runCLI(t, env, "", "-j", "model", "verify")
	if code != exitError || !strings.Contains(errOut, "model download") {
		t.Fatalf("expected verify failure with download hint: code=%d err=%q", code, errOut)
	}
	var vr struct {
		Valid bool `json:"valid"`
	}
	if err := json.Unmarshal([]byte(out), &vr); err != nil || vr.Valid {
		t.Fatalf("unexpected verify JSON: %q (%v)", out, err)
	}

	// model download --dry-run does not create directory or files
	dryDir := filepath.Join(tmp, "dry-model")
	code, out, errOut = runCLI(t, env, "", "-j", "model", "download", "--dir", dryDir, "--dry-run")
	if code != exitOK || errOut != "" {
		t.Fatalf("model download --dry-run failed: code=%d err=%q", code, errOut)
	}
	if _, err := os.Stat(dryDir); !os.IsNotExist(err) {
		t.Fatalf("dry-run created target directory %s", dryDir)
	}

	// Verify downloadVerifiedFile atomic write, SHA-256 check, oversize rejection, and cleanup.
	payload := []byte("verified model artifact bytes")
	sum := sha256.Sum256(payload)
	spec := lacuna.BundleFile{
		Name:   "artifact.bin",
		Size:   int64(len(payload)),
		SHA256: hex.EncodeToString(sum[:]),
	}
	var serveData []byte
	var serveStatus int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.Header.Get("User-Agent"), appName+"/") {
			t.Errorf("unexpected User-Agent: %q", r.Header.Get("User-Agent"))
		}
		if serveStatus != http.StatusOK {
			w.WriteHeader(serveStatus)
			return
		}
		_, _ = w.Write(serveData)
	}))
	defer srv.Close()

	dlDir := filepath.Join(tmp, "dl")
	if err := os.MkdirAll(dlDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// 1. Corrupt hash must fail and leave zero files behind.
	serveStatus = http.StatusOK
	serveData = []byte("corrupted model artifact byte") // same length, wrong hash
	if err := downloadVerifiedFile(context.Background(), srv.Client(), srv.URL+"/artifact.bin", dlDir, spec, &bytes.Buffer{}, false); err == nil {
		t.Fatal("accepted corrupted SHA-256")
	}
	if entries, _ := os.ReadDir(dlDir); len(entries) != 0 {
		t.Fatalf("corrupt download left files behind: %v", entries)
	}

	// 2. Oversized response must fail and leave zero files behind.
	serveData = append(append([]byte(nil), payload...), '!')
	if err := downloadVerifiedFile(context.Background(), srv.Client(), srv.URL+"/artifact.bin", dlDir, spec, &bytes.Buffer{}, false); err == nil {
		t.Fatal("accepted oversized download")
	}
	if entries, _ := os.ReadDir(dlDir); len(entries) != 0 {
		t.Fatalf("oversized download left files behind: %v", entries)
	}

	// 3. Valid download succeeds and verifies cleanly.
	serveData = payload
	if err := downloadVerifiedFile(context.Background(), srv.Client(), srv.URL+"/artifact.bin", dlDir, spec, &bytes.Buffer{}, false); err != nil {
		t.Fatalf("valid download failed: %v", err)
	}
	check := checkSingleBundleFile(context.Background(), dlDir, spec)
	if !check.OK {
		t.Fatalf("downloaded file failed verification: %+v", check)
	}
}

func TestLiveModelCLICommands(t *testing.T) {
	modelDir := os.Getenv("LACUNA_MODEL_DIR")
	if modelDir == "" {
		t.Skip("set LACUNA_MODEL_DIR to run live CLI model tests")
	}
	tmp := t.TempDir()
	env := map[string]string{
		"XDG_CONFIG_HOME":  filepath.Join(tmp, "cfg"),
		"XDG_DATA_HOME":    filepath.Join(tmp, "data"),
		"LACUNA_MODEL_DIR": modelDir,
	}

	// 1. model verify --load
	code, out, errOut := runCLI(t, env, "", "-j", "model", "verify", "--load")
	if code != exitOK || errOut != "" {
		t.Fatalf("model verify --load failed: code=%d err=%q", code, errOut)
	}
	if !strings.Contains(out, `"valid": true`) {
		t.Fatalf("unexpected verify output: %s", out)
	}

	// 2. scan clean vs finding (raw secret must never appear in output)
	const secret = "SilverTulip!734"
	code, _, errOut = runCLI(t, env, "Summarize the weekly meeting notes.", "scan")
	if code != exitOK || errOut != "" {
		t.Fatalf("clean scan failed: code=%d err=%q", code, errOut)
	}

	code, out, errOut = runCLI(t, env, "The password for the backup server is "+secret+".", "-j", "scan")
	if code != exitFinding || errOut != "" {
		t.Fatalf("finding scan got code=%d err=%q", code, errOut)
	}
	if strings.Contains(out, secret) || strings.Contains(errOut, secret) {
		t.Fatalf("scan leaked raw secret into output: %s", out)
	}

	// 3. redact with static, labeled, numbered, and --in-place --dry-run / real rewrite
	code, out, errOut = runCLI(t, env, "The password for the backup server is "+secret+".", "redact", "--mask-style", "labeled", "--mask-open", "[", "--mask-close", "]")
	if code != exitOK || errOut != "" || out != "The password for the backup server is [GENERIC_PASSWORD_SECRET]." {
		t.Fatalf("labeled redact got code=%d out=%q err=%q", code, out, errOut)
	}

	code, out, errOut = runCLI(t, env, "The password for the backup server is "+secret+".", "redact", "--mask-style", "numbered")
	if code != exitOK || errOut != "" || out != "The password for the backup server is <REDACTED_GENERIC_PASSWORD_SECRET_1>." {
		t.Fatalf("numbered redact got code=%d out=%q err=%q", code, out, errOut)
	}

	sampleFile := filepath.Join(tmp, "sample.txt")
	origText := "The password for the backup server is " + secret + ".\n"
	if err := os.WriteFile(sampleFile, []byte(origText), 0o640); err != nil {
		t.Fatal(err)
	}
	code, _, errOut = runCLI(t, env, "", "redact", "--in-place", "--dry-run", sampleFile)
	if code != exitOK || errOut != "" {
		t.Fatalf("redact --in-place --dry-run failed: code=%d err=%q", code, errOut)
	}
	afterDry, _ := os.ReadFile(sampleFile)
	if string(afterDry) != origText {
		t.Fatal("--dry-run modified file on disk")
	}
	code, _, errOut = runCLI(t, env, "", "redact", "--in-place", "--mask", "***", sampleFile)
	if code != exitOK || errOut != "" {
		t.Fatalf("redact --in-place failed: code=%d err=%q", code, errOut)
	}
	afterReal, _ := os.ReadFile(sampleFile)
	if string(afterReal) != "The password for the backup server is ***.\n" {
		t.Fatalf("unexpected in-place result: %q", string(afterReal))
	}

	// 4. serve NDJSON warm worker (analyze + redact + empty redact + bad JSON recovery)
	ndjsonIn := strings.Join([]string{
		`{"id":1,"text":"Summarize the report."}`,
		`{"id":2,"text":"The password for the backup server is ` + secret + `.","redact":true,"mask":"<MASK>"}`,
		`{"id":3,"text":"","redact":true}`,
		`{not-valid-json`,
	}, "\n") + "\n"
	code, out, errOut = runCLI(t, env, ndjsonIn, "serve")
	if code != exitOK || errOut != "" {
		t.Fatalf("serve failed: code=%d err=%q", code, errOut)
	}
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 4 {
		t.Fatalf("expected 4 serve lines, got %d: %q", len(lines), out)
	}
	var r1, r2, r3, r4 serveResponse
	if err := json.Unmarshal([]byte(lines[0]), &r1); err != nil || r1.Action != "allow" {
		t.Fatalf("unexpected r1: %q (%v)", lines[0], err)
	}
	if err := json.Unmarshal([]byte(lines[1]), &r2); err != nil || r2.Action != "redact" || r2.Text == nil || !strings.Contains(*r2.Text, "<MASK>") || strings.Contains(*r2.Text, secret) {
		t.Fatalf("unexpected r2: %q (%v)", lines[1], err)
	}
	if err := json.Unmarshal([]byte(lines[2]), &r3); err != nil || r3.Action != "allow" || r3.Text == nil || *r3.Text != "" {
		t.Fatalf("unexpected empty redact r3: %q (%v)", lines[2], err)
	}
	if err := json.Unmarshal([]byte(lines[3]), &r4); err != nil || r4.Error == "" {
		t.Fatalf("expected error in r4: %q", lines[3])
	}

	// 5. test bench smoke
	code, out, errOut = runCLI(t, env, "", "-j", "test", "bench", "--iterations", "1", "--warmup", "0", "--concurrent", "4")
	if code != exitOK || errOut != "" || !strings.Contains(out, `"concurrent-4"`) {
		t.Fatalf("test bench failed: code=%d err=%q out=%q", code, errOut, out)
	}

	// 6. test suite when LACUNA_REFERENCE is set
	if ref := os.Getenv("LACUNA_REFERENCE"); ref != "" {
		code, out, errOut = runCLI(t, env, "", "-j", "test", "suite", ref)
		if code != exitOK || errOut != "" || !strings.Contains(out, `"passed": true`) {
			t.Fatalf("test suite failed: code=%d err=%q out=%q", code, errOut, out)
		}
	}
}
