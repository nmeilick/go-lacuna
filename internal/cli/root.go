package cli

import (
	"fmt"
	"strings"

	"github.com/spf13/cobra"

	"github.com/nmeilick/go-lacuna/internal/matrix"
)

type globalOptions struct {
	configFile string
	modelDir   string
	workers    int
	workersSet bool
	tier       string
	json       bool
	verbose    int
	quiet      bool
	color      string
	colorSet   bool
}

func (a *App) rootCommand() *cobra.Command {
	cmd := a.command(&cobra.Command{
		Use:              appName,
		Annotations:      map[string]string{cobra.CommandDisplayNameAnnotation: a.name},
		Short:            "Detect and redact secrets locally with the Lacuna v10 CPU engine",
		Long:             "Run Lacuna v10 INT8 secret detection and redaction locally on CPU without Python or ONNX Runtime.\n\nRoot flags must appear before the command name; command flags appear after it.",
		SilenceUsage:     true,
		SilenceErrors:    true,
		TraverseChildren: true,
		Example: strings.Join([]string{
			"  " + a.name + " model download",
			"  " + a.name + " scan ./app.log",
			"  " + a.name + " redact --mask-style labeled ./app.log",
			"  " + a.name + " -j scan --text \"Password: example\"",
			"  " + a.name + " serve",
		}, "\n"),
	})
	cmd.CompletionOptions.HiddenDefaultCmd = true

	cmd.AddGroup(
		&cobra.Group{ID: "core", Title: "Core Commands:"},
		&cobra.Group{ID: "model", Title: "Model and Testing:"},
		&cobra.Group{ID: "util", Title: "Configuration and Utilities:"},
	)

	a.addRootFlags(cmd)

	scanCmd := a.scanCommand()
	scanCmd.GroupID = "core"
	redactCmd := a.redactCommand()
	redactCmd.GroupID = "core"
	serveCmd := a.serveCommand()
	serveCmd.GroupID = "core"

	modelCmd := a.modelCommand()
	modelCmd.GroupID = "model"
	testCmd := a.testCommand()
	testCmd.GroupID = "model"

	cfgCmd := a.configCommand()
	cfgCmd.GroupID = "util"
	verCmd := a.versionCommand()
	verCmd.GroupID = "util"

	cmd.AddCommand(scanCmd, redactCmd, serveCmd, modelCmd, testCmd, cfgCmd, verCmd)
	return cmd
}

func (a *App) command(cmd *cobra.Command) *cobra.Command {
	cmd.SilenceUsage = true
	cmd.SilenceErrors = true
	cmd.SetFlagErrorFunc(a.flagError)
	cmd.Flags().SortFlags = false
	cmd.PersistentFlags().SortFlags = false
	return cmd
}

func (a *App) addRootFlags(cmd *cobra.Command) {
	flags := cmd.Flags()
	flags.StringVarP(&a.globals.configFile, "config", "c", "", "Alternate TOML config file (env: LACUNA_CONFIG)")
	flags.StringVarP(&a.globals.modelDir, "model", "m", "", "Local v10 INT8 model directory (env: LACUNA_MODEL_DIR)")
	flags.IntVarP(&a.globals.workers, "workers", "w", 0, "Intra-op worker threads, 0 for auto (env: LACUNA_WORKERS)")
	flags.StringVar(&a.globals.tier, "tier", "", "CPU SIMD tier override (auto, avx512-vnni, avx-vnni, avx2, arm64-i8mm, arm64-dotprod, arm64-neon, scalar)")
	flags.BoolVarP(&a.globals.json, "json", "j", false, "Write structured JSON output to stdout")
	flags.CountVarP(&a.globals.verbose, "verbose", "v", "Increase diagnostic verbosity on stderr (-v, -vv)")
	flags.BoolVarP(&a.globals.quiet, "quiet", "q", false, "Suppress non-essential diagnostics on stderr")
	flags.StringVar(&a.globals.color, "color", "auto", "Color mode: auto, always, or never (env: LACUNA_COLOR)")
	flags.SetInterspersed(false)
}

func (a *App) prepare(cmd *cobra.Command, loadConfig bool) error {
	root := cmd.Root()
	a.globals.workersSet = root.Flags().Changed("workers")
	a.globals.colorSet = root.Flags().Changed("color")

	if loadConfig {
		eff, err := a.resolveEffectiveConfig(root)
		if err != nil {
			return err
		}
		a.effective = eff
	} else {
		color := a.globals.color
		if !a.globals.colorSet {
			color = defaultColorMode(a.getenv)
		}
		tier := "auto"
		if root.Flags().Changed("tier") {
			tier = a.globals.tier
		}
		workers := 0
		if a.globals.workersSet {
			workers = a.globals.workers
		}
		a.effective = effectiveConfig{
			Color:   color,
			Tier:    tier,
			Workers: workers,
		}
	}

	switch a.effective.Color {
	case "auto", "always", "never":
	default:
		return newUsageError(
			fmt.Sprintf("invalid --color value %q", a.effective.Color),
			"valid values: auto, always, never",
		)
	}

	if a.effective.Workers < 0 || a.effective.Workers > 32 {
		return newUsageError(
			fmt.Sprintf("invalid --workers value %d", a.effective.Workers),
			"valid range: 0 (auto) or 1..32",
		)
	}

	if a.effective.Tier != "" && a.effective.Tier != "auto" {
		tier, ok := matrix.ParseTier(a.effective.Tier)
		if !ok {
			return newUsageError(
				fmt.Sprintf("unknown --tier value %q", a.effective.Tier),
				"supported tiers on this CPU: "+strings.Join(supportedTierNames(), ", "),
			)
		}
		if !tierSupported(tier) {
			return newUsageError(
				fmt.Sprintf("tier %q is not supported on this CPU", a.effective.Tier),
				"supported tiers on this CPU: "+strings.Join(supportedTierNames(), ", "),
			)
		}
		matrix.SetTier(tier)
	}
	return nil
}

func supportedTierNames() []string {
	tiers := matrix.SupportedTiers()
	names := make([]string, len(tiers))
	for i, t := range tiers {
		names[i] = t.String()
	}
	return names
}

func tierSupported(target matrix.Tier) bool {
	for _, t := range matrix.SupportedTiers() {
		if t == target {
			return true
		}
	}
	return false
}

func noArgs(cmd *cobra.Command, args []string) error {
	if len(args) == 0 {
		return nil
	}
	return newUsageError(
		fmt.Sprintf("%s does not accept positional arguments (got %d)", cmd.CommandPath(), len(args)),
		fmt.Sprintf("run %q for usage", cmd.CommandPath()+" --help"),
	)
}

func exactArgs(n int, name string) cobra.PositionalArgs {
	return func(cmd *cobra.Command, args []string) error {
		if len(args) == n {
			return nil
		}
		if len(args) < n {
			return newUsageError(
				fmt.Sprintf("missing required argument <%s>", name),
				fmt.Sprintf("usage: %s", cmd.UseLine()),
			)
		}
		return newUsageError(
			fmt.Sprintf("expected %d argument(s), got %d", n, len(args)),
			fmt.Sprintf("usage: %s", cmd.UseLine()),
		)
	}
}
