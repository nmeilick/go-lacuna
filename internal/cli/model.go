package cli

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/spf13/cobra"

	lacuna "github.com/nmeilick/go-lacuna"
	"github.com/nmeilick/go-lacuna/internal/buildinfo"
	"github.com/nmeilick/go-lacuna/internal/matrix"
	"github.com/nmeilick/go-lacuna/labels"
)

const defaultModelBaseURL = "https://huggingface.co/leverage-computer/lacuna/resolve/" + lacuna.PinnedRevision

func (a *App) modelCommand() *cobra.Command {
	cmd := a.command(&cobra.Command{
		Use:   "model",
		Short: "Download, verify, and inspect the pinned Lacuna v10 model",
	})
	cmd.AddCommand(
		a.modelInfoCommand(),
		a.modelLabelsCommand(),
		a.modelVerifyCommand(),
		a.modelDownloadCommand(),
	)
	return cmd
}

type fileVerifyResult struct {
	Name           string `json:"name"`
	ExpectedSize   int64  `json:"expected_size"`
	ActualSize     int64  `json:"actual_size"`
	ExpectedSHA256 string `json:"expected_sha256"`
	ActualSHA256   string `json:"actual_sha256,omitempty"`
	OK             bool   `json:"ok"`
	Status         string `json:"status"`
}

func checkSingleBundleFile(ctx context.Context, dir string, spec lacuna.BundleFile) fileVerifyResult {
	res := fileVerifyResult{
		Name:           spec.Name,
		ExpectedSize:   spec.Size,
		ExpectedSHA256: spec.SHA256,
	}
	path := filepath.Join(dir, spec.Name)
	st, err := os.Lstat(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			res.Status = "missing"
		} else {
			res.Status = "unreadable"
		}
		return res
	}
	if !st.Mode().IsRegular() {
		res.Status = "not-regular-file"
		return res
	}
	res.ActualSize = st.Size()
	if st.Size() != spec.Size {
		res.Status = "size-mismatch"
		return res
	}
	f, err := os.Open(path)
	if err != nil {
		res.Status = "unreadable"
		return res
	}
	defer f.Close()
	h := sha256.New()
	buf := make([]byte, 1<<20)
	var total int64
	for {
		if ctx.Err() != nil {
			res.Status = "canceled"
			return res
		}
		n, rerr := f.Read(buf)
		if n > 0 {
			total += int64(n)
			if total > spec.Size {
				res.ActualSize = total
				res.Status = "size-mismatch"
				return res
			}
			h.Write(buf[:n])
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			res.Status = "read-error"
			return res
		}
	}
	if total != spec.Size {
		res.ActualSize = total
		res.Status = "size-mismatch"
		return res
	}
	res.ActualSHA256 = hex.EncodeToString(h.Sum(nil))
	if res.ActualSHA256 != spec.SHA256 {
		res.Status = "checksum-mismatch"
		return res
	}
	res.OK = true
	res.Status = "ok"
	return res
}

func (a *App) modelDownloadCommand() *cobra.Command {
	var dirOverride string
	var baseURL string
	var force bool
	var dryRun bool
	var timeout time.Duration

	cmd := a.command(&cobra.Command{
		Use:     "download",
		Aliases: []string{"update"},
		Short:   "Download or update the verified Lacuna v10 INT8 model files",
		Long:    "Fetch the three pinned Apache-2.0 Lacuna v10 INT8 files from Hugging Face (or --base-url), verify every byte size and SHA-256 checksum, and atomically move them into place.\nExisting files that already match the pinned checksums are skipped unless --force is passed.",
		Args:    noArgs,
		Example: strings.Join([]string{
			"  " + a.name + " model download",
			"  " + a.name + " model update --dir /var/lib/lacuna/v10",
			"  " + a.name + " model download --dry-run",
		}, "\n"),
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			targetDir := a.effective.ModelDir
			if strings.TrimSpace(dirOverride) != "" {
				targetDir = expandHome(strings.TrimSpace(dirOverride), a.getenv)
			}
			if targetDir == "" {
				return newUsageError("target directory cannot be empty", "pass --dir <path>")
			}
			base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
			if base == "" {
				base = defaultModelBaseURL
			}
			if timeout <= 0 {
				return newUsageError("--timeout must be positive", "for example --timeout 15m")
			}

			if !dryRun {
				if err := os.MkdirAll(targetDir, 0o755); err != nil {
					return newRunError(fmt.Sprintf("failed to create model directory %s", targetDir), "", err)
				}
			}

			ctx, cancel := context.WithTimeout(cmd.Context(), timeout)
			defer cancel()

			client := &http.Client{}
			type dlItem struct {
				Name   string `json:"name"`
				Size   int64  `json:"size"`
				SHA256 string `json:"sha256"`
				Status string `json:"status"`
			}
			files := lacuna.PinnedFiles()
			results := make([]dlItem, 0, len(files))

			for _, spec := range files {
				if !force {
					check := checkSingleBundleFile(ctx, targetDir, spec)
					if err := ctx.Err(); err != nil {
						return err
					}
					if check.OK {
						results = append(results, dlItem{
							Name: spec.Name, Size: spec.Size, SHA256: spec.SHA256, Status: "up-to-date",
						})
						a.diagf(1, "%s: already verified", spec.Name)
						continue
					}
				}
				if dryRun {
					results = append(results, dlItem{
						Name: spec.Name, Size: spec.Size, SHA256: spec.SHA256, Status: "would-download",
					})
					continue
				}

				url := base + "/" + spec.Name
				if !a.globals.quiet {
					fmt.Fprintf(a.stderr, "downloading %s (%.1f MiB)...\n", spec.Name, float64(spec.Size)/(1<<20))
				}
				if err := downloadVerifiedFile(ctx, client, url, targetDir, spec, a.stderr, !a.globals.quiet && a.isTTY(a.stderr)); err != nil {
					return newRunError(fmt.Sprintf("failed to download %s", spec.Name), "re-run '"+a.name+" model download' to retry", err)
				}
				results = append(results, dlItem{
					Name: spec.Name, Size: spec.Size, SHA256: spec.SHA256, Status: "downloaded",
				})
			}

			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{
					"dir":      targetDir,
					"revision": lacuna.PinnedRevision,
					"base_url": base,
					"dry_run":  dryRun,
					"files":    results,
				})
			}
			tw := newTable(a.stdout)
			fmt.Fprintln(tw, "FILE\tSIZE\tSTATUS")
			for _, r := range results {
				fmt.Fprintf(tw, "%s\t%d\t%s\n", r.Name, r.Size, r.Status)
			}
			if err := tw.Flush(); err != nil {
				return err
			}
			fmt.Fprintf(a.stdout, "model directory: %s\n", targetDir)
			return nil
		},
	})

	f := cmd.Flags()
	f.StringVar(&dirOverride, "dir", "", "Target directory (defaults to resolved --model / LACUNA_MODEL_DIR / XDG data dir)")
	f.StringVar(&baseURL, "base-url", defaultModelBaseURL, "Base URL serving the three pinned v10 files")
	f.BoolVar(&force, "force", false, "Re-download files even if they already match the pinned checksums")
	f.BoolVar(&dryRun, "dry-run", false, "Show which files would be downloaded without writing to disk")
	f.DurationVar(&timeout, "timeout", 15*time.Minute, "Overall download timeout")
	return cmd
}

func downloadVerifiedFile(ctx context.Context, client *http.Client, url, dir string, spec lacuna.BundleFile, progressOut io.Writer, showProgress bool) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", appName+"/"+buildinfo.ModuleVersion())

	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %s from %s", resp.Status, url)
	}
	if resp.ContentLength >= 0 && resp.ContentLength != spec.Size {
		return fmt.Errorf("unexpected Content-Length %d (expected %d)", resp.ContentLength, spec.Size)
	}

	tmp, err := os.CreateTemp(dir, "."+spec.Name+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	committed := false
	defer func() {
		if !committed {
			_ = tmp.Close()
			_ = os.Remove(tmpPath)
		}
	}()

	h := sha256.New()
	limited := io.LimitReader(resp.Body, spec.Size+1)
	buf := make([]byte, 256<<10)
	var written int64
	lastReport := time.Now()

	for {
		n, rerr := limited.Read(buf)
		if n > 0 {
			written += int64(n)
			if written > spec.Size {
				return fmt.Errorf("response exceeded expected size %d bytes", spec.Size)
			}
			if _, werr := tmp.Write(buf[:n]); werr != nil {
				return werr
			}
			h.Write(buf[:n])
			if showProgress && time.Since(lastReport) >= 500*time.Millisecond {
				fmt.Fprintf(progressOut, "\r  %s: %.1f / %.1f MiB (%.0f%%)", spec.Name, float64(written)/(1<<20), float64(spec.Size)/(1<<20), 100*float64(written)/float64(spec.Size))
				lastReport = time.Now()
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return rerr
		}
	}
	if showProgress && spec.Size > (1<<20) {
		fmt.Fprintf(progressOut, "\r  %s: %.1f / %.1f MiB (100%%)\n", spec.Name, float64(written)/(1<<20), float64(spec.Size)/(1<<20))
	}
	if written != spec.Size {
		return fmt.Errorf("truncated download: got %d bytes, expected %d", written, spec.Size)
	}
	gotHash := hex.EncodeToString(h.Sum(nil))
	if gotHash != spec.SHA256 {
		return fmt.Errorf("SHA-256 mismatch: got %s, expected %s", gotHash, spec.SHA256)
	}
	if err := tmp.Chmod(0o644); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, filepath.Join(dir, spec.Name)); err != nil {
		return err
	}
	committed = true
	return nil
}

func (a *App) modelVerifyCommand() *cobra.Command {
	var load bool
	cmd := a.command(&cobra.Command{
		Use:   "verify",
		Short: "Verify file sizes and SHA-256 checksums of a local model bundle",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			dir := a.effective.ModelDir
			specs := lacuna.PinnedFiles()
			results := make([]fileVerifyResult, len(specs))
			allOK := true
			for i, spec := range specs {
				r := checkSingleBundleFile(cmd.Context(), dir, spec)
				if err := cmd.Context().Err(); err != nil {
					return err
				}
				results[i] = r
				if !r.OK {
					allOK = false
				}
			}

			var loadDuration time.Duration
			if allOK && load {
				t0 := time.Now()
				e, err := a.openEngine(cmd.Context())
				if err != nil {
					return err
				}
				loadDuration = time.Since(t0)
				e.Close(context.Background())
			}

			if a.globals.json {
				payload := map[string]any{
					"dir":      dir,
					"revision": lacuna.PinnedRevision,
					"valid":    allOK,
					"files":    results,
				}
				if load && allOK {
					payload["load_ms"] = float64(loadDuration) / 1e6
				}
				if err := writeJSON(a.stdout, payload); err != nil {
					return err
				}
			} else {
				st := styles{enabled: a.stdoutColor()}
				tw := newTable(a.stdout)
				fmt.Fprintln(tw, "FILE\tSIZE\tSTATUS")
				for _, r := range results {
					status := r.Status
					if r.OK {
						status = st.ok("ok")
					} else {
						status = st.warn(status)
					}
					fmt.Fprintf(tw, "%s\t%d / %d\t%s\n", r.Name, r.ActualSize, r.ExpectedSize, status)
				}
				if err := tw.Flush(); err != nil {
					return err
				}
				if load && allOK {
					fmt.Fprintf(a.stdout, "loaded in %.0f ms (tier=%s)\n", float64(loadDuration)/1e6, matrix.ActiveTier())
				}
			}
			if !allOK {
				return newRunError(fmt.Sprintf("model bundle verification failed for %s", dir), "run '"+a.name+" model download' to fetch or repair missing/corrupt files", nil)
			}
			return nil
		},
	})
	cmd.Flags().BoolVar(&load, "load", false, "Also load and initialize the model engine after verifying checksums")
	return cmd
}

func (a *App) modelInfoCommand() *cobra.Command {
	return a.command(&cobra.Command{
		Use:   "info",
		Short: "Show pinned model metadata and detected CPU SIMD tiers",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			tiers := supportedTierNames()
			specs := lacuna.PinnedFiles()
			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{
					"revision":        lacuna.PinnedRevision,
					"source_url":      defaultModelBaseURL,
					"model_dir":       a.effective.ModelDir,
					"arch":            runtime.GOOS + "/" + runtime.GOARCH,
					"active_tier":     matrix.ActiveTier().String(),
					"supported_tiers": tiers,
					"default_workers": matrix.DefaultWorkers(),
					"files":           specs,
					"labels":          labels.Order(),
				})
			}
			tw := newTable(a.stdout)
			fmt.Fprintf(tw, "pinned_revision\t%s\n", lacuna.PinnedRevision)
			fmt.Fprintf(tw, "model_dir\t%s\n", a.effective.ModelDir)
			fmt.Fprintf(tw, "arch\t%s/%s\n", runtime.GOOS, runtime.GOARCH)
			fmt.Fprintf(tw, "active_tier\t%s\n", matrix.ActiveTier())
			fmt.Fprintf(tw, "supported_tiers\t%s\n", strings.Join(tiers, ", "))
			fmt.Fprintf(tw, "default_workers\t%d\n", matrix.DefaultWorkers())
			if err := tw.Flush(); err != nil {
				return err
			}
			fmt.Fprintln(a.stdout)
			ft := newTable(a.stdout)
			fmt.Fprintln(ft, "FILE\tBYTES\tSHA256")
			for _, s := range specs {
				fmt.Fprintf(ft, "%s\t%d\t%s\n", s.Name, s.Size, s.SHA256)
			}
			return ft.Flush()
		},
	})
}

func (a *App) modelLabelsCommand() *cobra.Command {
	return a.command(&cobra.Command{
		Use:     "labels",
		Aliases: []string{"ls"},
		Short:   "List the 10 Lacuna v10 detection categories",
		Args:    noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, false); err != nil {
				return err
			}
			order := labels.Order()
			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{"labels": order[:]})
			}
			for _, l := range order {
				fmt.Fprintln(a.stdout, l)
			}
			return nil
		},
	})
}
