package cli

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	toml "github.com/pelletier/go-toml/v2"
	"github.com/spf13/cobra"

	lacuna "github.com/nmeilick/go-lacuna"
	"github.com/nmeilick/go-lacuna/internal/matrix"
	"github.com/nmeilick/go-lacuna/labels"
)

type fileConfig struct {
	ModelDir     string   `toml:"model_dir"`
	Workers      int      `toml:"workers"`
	Tier         string   `toml:"tier"`
	Color        string   `toml:"color"`
	Mask         string   `toml:"mask"`
	MaskStyle    string   `toml:"mask_style"`
	MaskOpen     string   `toml:"mask_open"`
	MaskClose    string   `toml:"mask_close"`
	RejectLabels []string `toml:"reject_labels"`
	AllowLabels  []string `toml:"allow_labels"`
	CacheBytes   int      `toml:"cache_bytes"`
	Timeout      string   `toml:"timeout"`
}

type effectiveConfig struct {
	ConfigPath   string
	ModelDir     string
	Workers      int
	Tier         string
	Color        string
	Mask         string
	MaskStyle    string
	MaskOpen     string
	MaskClose    string
	RejectLabels []string
	AllowLabels  []string
	CacheBytes   int
	Timeout      time.Duration
}

func (a *App) userConfigPath() string {
	if xdg := strings.TrimSpace(a.getenv("XDG_CONFIG_HOME")); xdg != "" {
		return filepath.Join(xdg, appName, "config.toml")
	}
	if home := strings.TrimSpace(a.getenv("HOME")); home != "" {
		return filepath.Join(home, ".config", appName, "config.toml")
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, ".config", appName, "config.toml")
	}
	return filepath.Join(".", appName+".toml")
}

func systemConfigPath() string {
	return filepath.Join("/etc", appName, "config.toml")
}

func (a *App) defaultModelDir() string {
	if xdg := strings.TrimSpace(a.getenv("XDG_DATA_HOME")); xdg != "" {
		return filepath.Join(xdg, appName, "models", "v10")
	}
	if home := strings.TrimSpace(a.getenv("HOME")); home != "" {
		return filepath.Join(home, ".local", "share", appName, "models", "v10")
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, ".local", "share", appName, "models", "v10")
	}
	return filepath.Join(".", "models", "v10")
}

func (a *App) resolveConfigPath(explicit string) (string, bool) {
	if p := strings.TrimSpace(explicit); p != "" {
		return p, true
	}
	if p := strings.TrimSpace(a.getenv("LACUNA_CONFIG")); p != "" {
		return p, true
	}
	userPath := a.userConfigPath()
	if _, err := os.Stat(userPath); err == nil {
		return userPath, false
	}
	sysPath := systemConfigPath()
	if _, err := os.Stat(sysPath); err == nil {
		return sysPath, false
	}
	return userPath, false
}

func (a *App) readAndValidateConfig(path string) (fileConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return fileConfig{}, err
	}
	var cfg fileConfig
	dec := toml.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		return fileConfig{}, newRunError(fmt.Sprintf("invalid config file %s", path), "fix syntax or unknown keys and run '"+a.name+" config validate'", err)
	}
	if err := a.validateFileConfig(cfg, path); err != nil {
		return fileConfig{}, err
	}
	return cfg, nil
}

func (a *App) validateFileConfig(cfg fileConfig, path string) error {
	if cfg.Workers < 0 || cfg.Workers > 32 {
		return newUsageError(fmt.Sprintf("invalid workers %d in %s", cfg.Workers, path), "valid range: 0 (auto) or 1..32")
	}
	if cfg.Tier != "" && cfg.Tier != "auto" {
		if _, ok := matrix.ParseTier(cfg.Tier); !ok {
			return newUsageError(fmt.Sprintf("unknown tier %q in %s", cfg.Tier, path), "use auto or a valid tier name")
		}
	}
	if cfg.Color != "" && cfg.Color != "auto" && cfg.Color != "always" && cfg.Color != "never" {
		return newUsageError(fmt.Sprintf("invalid color %q in %s", cfg.Color, path), "valid values: auto, always, never")
	}
	if cfg.MaskStyle != "" && cfg.MaskStyle != "static" && cfg.MaskStyle != "labeled" && cfg.MaskStyle != "numbered" {
		return newUsageError(fmt.Sprintf("invalid mask_style %q in %s", cfg.MaskStyle, path), "valid values: static, labeled, numbered")
	}
	rejectSet := make(map[string]bool, len(cfg.RejectLabels))
	for _, lbl := range cfg.RejectLabels {
		if !labels.Valid(lbl) {
			return newUsageError(fmt.Sprintf("unknown label %q in reject_labels (%s)", lbl, path), "run '"+a.name+" model labels' to list valid labels")
		}
		rejectSet[lbl] = true
	}
	for _, lbl := range cfg.AllowLabels {
		if !labels.Valid(lbl) {
			return newUsageError(fmt.Sprintf("unknown label %q in allow_labels (%s)", lbl, path), "run '"+a.name+" model labels' to list valid labels")
		}
		if rejectSet[lbl] {
			return newUsageError(fmt.Sprintf("label %q cannot appear in both reject_labels and allow_labels (%s)", lbl, path), "")
		}
	}
	if cfg.CacheBytes != 0 && (cfg.CacheBytes < 4096 || cfg.CacheBytes > 1<<30) {
		return newUsageError(fmt.Sprintf("invalid cache_bytes %d in %s", cfg.CacheBytes, path), "valid range: 4096..1073741824")
	}
	if cfg.Timeout != "" {
		d, err := time.ParseDuration(cfg.Timeout)
		if err != nil || d <= 0 || d > 10*time.Minute {
			return newUsageError(fmt.Sprintf("invalid timeout %q in %s", cfg.Timeout, path), "use a positive Go duration up to 10m (for example 1m)")
		}
	}
	return nil
}

// resolveEffectiveConfig merges built-in defaults < TOML config < LACUNA_* env < CLI flags.
func (a *App) resolveEffectiveConfig(root *cobra.Command) (effectiveConfig, error) {
	eff := effectiveConfig{
		ModelDir:  a.defaultModelDir(),
		Tier:      "auto",
		Color:     "auto",
		Mask:      lacuna.Marker,
		MaskStyle: "static",
		MaskOpen:  "<REDACTED_",
		MaskClose: ">",
		Timeout:   time.Minute,
	}

	cfgPath, explicit := a.resolveConfigPath(a.globals.configFile)
	if _, err := os.Stat(cfgPath); err == nil {
		eff.ConfigPath = cfgPath
		fc, err := a.readAndValidateConfig(cfgPath)
		if err != nil {
			return effectiveConfig{}, err
		}
		if fc.ModelDir != "" {
			eff.ModelDir = expandHome(fc.ModelDir, a.getenv)
		}
		if fc.Workers > 0 {
			eff.Workers = fc.Workers
		}
		if fc.Tier != "" {
			eff.Tier = fc.Tier
		}
		if fc.Color != "" {
			eff.Color = fc.Color
		}
		if fc.Mask != "" {
			eff.Mask = fc.Mask
		}
		if fc.MaskStyle != "" {
			eff.MaskStyle = fc.MaskStyle
		}
		if fc.MaskOpen != "" {
			eff.MaskOpen = fc.MaskOpen
		}
		if fc.MaskClose != "" {
			eff.MaskClose = fc.MaskClose
		}
		eff.RejectLabels = append([]string(nil), fc.RejectLabels...)
		eff.AllowLabels = append([]string(nil), fc.AllowLabels...)
		eff.CacheBytes = fc.CacheBytes
		if fc.Timeout != "" {
			eff.Timeout, _ = time.ParseDuration(fc.Timeout)
		}
	} else if explicit {
		return effectiveConfig{}, newRunError(fmt.Sprintf("config file not found: %s", cfgPath), "check --config / LACUNA_CONFIG or run '"+a.name+" config init'", err)
	}

	// Environment overrides.
	if v := strings.TrimSpace(a.getenv("LACUNA_MODEL_DIR")); v != "" {
		eff.ModelDir = expandHome(v, a.getenv)
	}
	if v := strings.TrimSpace(a.getenv("LACUNA_WORKERS")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil {
			return effectiveConfig{}, newUsageError(fmt.Sprintf("invalid LACUNA_WORKERS value %q", v), "set an integer from 0 to 32")
		}
		eff.Workers = n
	}
	if v := strings.TrimSpace(a.getenv("LACUNA_COLOR")); v != "" {
		eff.Color = v
	}

	// CLI flag overrides.
	if root.Flags().Changed("model") {
		eff.ModelDir = expandHome(a.globals.modelDir, a.getenv)
	}
	if a.globals.workersSet {
		eff.Workers = a.globals.workers
	}
	if root.Flags().Changed("tier") {
		eff.Tier = a.globals.tier
	}
	if a.globals.colorSet {
		eff.Color = a.globals.color
	}
	return eff, nil
}

func expandHome(path string, getenv func(string) string) string {
	if path == "~" || strings.HasPrefix(path, "~/") {
		home := strings.TrimSpace(getenv("HOME"))
		if home == "" {
			home, _ = os.UserHomeDir()
		}
		if home != "" {
			if path == "~" {
				return home
			}
			return filepath.Join(home, path[2:])
		}
	}
	return path
}

func defaultConfigTOML(modelDir string) string {
	return fmt.Sprintf(`# go-lacuna configuration
# Precedence: CLI flags > LACUNA_* environment variables > this file > defaults.

model_dir = %q
workers = 0
tier = "auto"
color = "auto"

# Redaction defaults
mask = "[REDACTED]"
mask_style = "static"
mask_open = "<REDACTED_"
mask_close = ">"
reject_labels = []
allow_labels = []
timeout = "1m"
`, modelDir)
}

func (a *App) configCommand() *cobra.Command {
	cmd := a.command(&cobra.Command{
		Use:   "config",
		Short: "Inspect, initialize, edit, and validate configuration",
	})
	cmd.AddCommand(
		a.configPathCommand(),
		a.configShowCommand(),
		a.configInitCommand(),
		a.configValidateCommand(),
		a.configEditCommand(),
	)
	return cmd
}

func (a *App) configPathCommand() *cobra.Command {
	var all bool
	cmd := a.command(&cobra.Command{
		Use:   "path",
		Short: "Print the active configuration file path",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, false); err != nil {
				return err
			}
			active, _ := a.resolveConfigPath(a.globals.configFile)
			searched := []string{a.userConfigPath(), systemConfigPath()}
			if p := strings.TrimSpace(a.globals.configFile); p != "" {
				searched = append([]string{p}, searched...)
			} else if p := strings.TrimSpace(a.getenv("LACUNA_CONFIG")); p != "" {
				searched = append([]string{p}, searched...)
			}
			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{
					"active":   active,
					"searched": searched,
				})
			}
			if all {
				for _, p := range searched {
					fmt.Fprintln(a.stdout, p)
				}
				return nil
			}
			fmt.Fprintln(a.stdout, active)
			return nil
		},
	})
	cmd.Flags().BoolVar(&all, "all", false, "List all searched configuration paths in priority order")
	return cmd
}

func (a *App) configShowCommand() *cobra.Command {
	return a.command(&cobra.Command{
		Use:   "show",
		Short: "Print the effective configuration",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, true); err != nil {
				return err
			}
			eff := a.effective
			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{
					"config_path":   eff.ConfigPath,
					"model_dir":     eff.ModelDir,
					"workers":       eff.Workers,
					"tier":          eff.Tier,
					"color":         eff.Color,
					"mask":          eff.Mask,
					"mask_style":    eff.MaskStyle,
					"mask_open":     eff.MaskOpen,
					"mask_close":    eff.MaskClose,
					"reject_labels": nonNilSlice(eff.RejectLabels),
					"allow_labels":  nonNilSlice(eff.AllowLabels),
					"cache_bytes":   eff.CacheBytes,
					"timeout":       eff.Timeout.String(),
				})
			}
			cfgLabel := eff.ConfigPath
			if cfgLabel == "" {
				cfgLabel = "(none; using defaults/env/flags)"
			}
			tw := newTable(a.stdout)
			fmt.Fprintf(tw, "config_path\t%s\n", cfgLabel)
			fmt.Fprintf(tw, "model_dir\t%s\n", eff.ModelDir)
			fmt.Fprintf(tw, "workers\t%d\n", eff.Workers)
			fmt.Fprintf(tw, "tier\t%s\n", eff.Tier)
			fmt.Fprintf(tw, "color\t%s\n", eff.Color)
			fmt.Fprintf(tw, "mask\t%s\n", eff.Mask)
			fmt.Fprintf(tw, "mask_style\t%s\n", eff.MaskStyle)
			fmt.Fprintf(tw, "mask_open\t%s\n", eff.MaskOpen)
			fmt.Fprintf(tw, "mask_close\t%s\n", eff.MaskClose)
			fmt.Fprintf(tw, "reject_labels\t%s\n", strings.Join(eff.RejectLabels, ","))
			fmt.Fprintf(tw, "allow_labels\t%s\n", strings.Join(eff.AllowLabels, ","))
			fmt.Fprintf(tw, "timeout\t%s\n", eff.Timeout)
			return tw.Flush()
		},
	})
}

func (a *App) configInitCommand() *cobra.Command {
	var dest string
	var yes bool
	cmd := a.command(&cobra.Command{
		Use:     "init",
		Aliases: []string{"create"},
		Short:   "Write a default user configuration file",
		Args:    noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, false); err != nil {
				return err
			}
			target := strings.TrimSpace(dest)
			if target == "" {
				target = a.userConfigPath()
			}
			target = expandHome(target, a.getenv)
			var backupPath string
			if _, err := os.Stat(target); err == nil {
				if !yes {
					if !a.stdinIsTTY() {
						return newUsageError(
							fmt.Sprintf("config file already exists: %s", target),
							"pass --yes to overwrite it (a timestamped backup will be created)",
						)
					}
					fmt.Fprintf(a.stderr, "Overwrite existing config file %s? [y/N]: ", target)
					rd := bufio.NewReader(a.stdin)
					line, _ := rd.ReadString('\n')
					ans := strings.ToLower(strings.TrimSpace(line))
					if ans != "y" && ans != "yes" {
						return newRunError("aborted; existing config file kept", "", nil)
					}
				}
				backupPath = target + ".bak." + time.Now().Format("20060102-150405")
				old, err := os.ReadFile(target)
				if err != nil {
					return newRunError("failed to read existing config for backup", "", err)
				}
				if err := os.WriteFile(backupPath, old, 0o600); err != nil {
					return newRunError("failed to create config backup", "", err)
				}
			}
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return newRunError("failed to create config directory", "", err)
			}
			content := defaultConfigTOML(a.defaultModelDir())
			if err := atomicWriteFile(target, []byte(content), 0o644); err != nil {
				return newRunError("failed to write config file", "", err)
			}
			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{
					"path":   target,
					"backup": backupPath,
				})
			}
			fmt.Fprintf(a.stdout, "wrote %s\n", target)
			if backupPath != "" {
				fmt.Fprintf(a.stderr, "backup saved to %s\n", backupPath)
			}
			return nil
		},
	})
	cmd.Flags().StringVar(&dest, "path", "", "Destination path (defaults to user config path)")
	cmd.Flags().BoolVarP(&yes, "yes", "y", false, "Overwrite an existing config file without prompting")
	return cmd
}

func (a *App) configValidateCommand() *cobra.Command {
	var target string
	cmd := a.command(&cobra.Command{
		Use:   "validate",
		Short: "Validate configuration file syntax and values",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, false); err != nil {
				return err
			}
			p := strings.TrimSpace(target)
			if p == "" {
				p, _ = a.resolveConfigPath(a.globals.configFile)
			}
			p = expandHome(p, a.getenv)
			if _, err := os.Stat(p); errors.Is(err, os.ErrNotExist) {
				return newRunError(fmt.Sprintf("config file does not exist: %s", p), "run '"+a.name+" config init' to create one", err)
			}
			if _, err := a.readAndValidateConfig(p); err != nil {
				return err
			}
			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{"path": p, "valid": true})
			}
			fmt.Fprintf(a.stdout, "valid: %s\n", p)
			return nil
		},
	})
	cmd.Flags().StringVar(&target, "path", "", "Config file path to validate")
	return cmd
}

func (a *App) configEditCommand() *cobra.Command {
	var editorOverride string
	cmd := a.command(&cobra.Command{
		Use:   "edit",
		Short: "Open the user configuration file in an editor",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, false); err != nil {
				return err
			}
			if a.globals.json {
				return newUsageError("--json is not supported by 'config edit'", "run 'config edit' without --json")
			}
			target := a.userConfigPath()
			if p := strings.TrimSpace(a.globals.configFile); p != "" {
				target = p
			} else if p := strings.TrimSpace(a.getenv("LACUNA_CONFIG")); p != "" {
				target = p
			}
			if _, err := os.Stat(target); errors.Is(err, os.ErrNotExist) {
				return newRunError(fmt.Sprintf("config file does not exist: %s", target), "run '"+a.name+" config init' first", err)
			}
			editor := a.resolveEditor(editorOverride)
			if editor == "" {
				return newRunError("no editor found", "pass --editor or set LACUNA_EDITOR / VISUAL / EDITOR", nil)
			}
			parts := strings.Fields(editor)
			ec := exec.CommandContext(cmd.Context(), parts[0], append(parts[1:], target)...)
			ec.Stdin = a.stdin
			ec.Stdout = a.stdout
			ec.Stderr = a.stderr
			if err := ec.Run(); err != nil {
				return newRunError(fmt.Sprintf("editor %q exited with error", editor), "", err)
			}
			return nil
		},
	})
	cmd.Flags().StringVar(&editorOverride, "editor", "", "Editor command to launch (overrides LACUNA_EDITOR, VISUAL, EDITOR)")
	return cmd
}

func (a *App) resolveEditor(override string) string {
	for _, cand := range []string{override, a.getenv("LACUNA_EDITOR"), a.getenv("VISUAL"), a.getenv("EDITOR")} {
		if strings.TrimSpace(cand) != "" {
			return strings.TrimSpace(cand)
		}
	}
	var fallbacks []string
	switch runtime.GOOS {
	case "windows":
		fallbacks = []string{"notepad.exe"}
	case "darwin":
		fallbacks = []string{"nano", "vim", "vi"}
	default:
		fallbacks = []string{"/usr/bin/sensible-editor", "editor", "nano", "vim", "vi"}
	}
	for _, name := range fallbacks {
		if _, err := exec.LookPath(name); err == nil {
			return name
		}
	}
	return ""
}

func atomicWriteFile(path string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	ok := false
	defer func() {
		if !ok {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	ok = true
	return nil
}

func nonNilSlice[T any](s []T) []T {
	if s == nil {
		return []T{}
	}
	return s
}
