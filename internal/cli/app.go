package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"text/tabwriter"

	"github.com/spf13/cobra"

	"github.com/nmeilick/go-lacuna/internal/matrix"
)

const (
	appName         = "go-lacuna"
	exitOK          = 0
	exitFinding     = 1
	exitError       = 2
	exitInterrupted = 130
)

// App owns one CLI invocation with injectable streams and environment for tests.
type App struct {
	stdin  io.Reader
	stdout io.Writer
	stderr io.Writer
	env    func(string) string
	name   string

	globals   globalOptions
	effective effectiveConfig
	signals   *signalState
}

// NewApp constructs an App backed by the process environment.
func NewApp(name string, stdin io.Reader, stdout, stderr io.Writer) *App {
	if name == "" {
		name = appName
	}
	return &App{
		name:   name,
		stdin:  stdin,
		stdout: stdout,
		stderr: stderr,
		env:    os.Getenv,
	}
}

// SetEnv overrides environment lookup (used by tests).
func (a *App) SetEnv(fn func(string) string) { a.env = fn }

// Run executes args and returns the exit status code.
func (a *App) Run(args []string) int {
	sortCommands := cobra.EnableCommandSorting
	cobra.EnableCommandSorting = false
	defer func() { cobra.EnableCommandSorting = sortCommands }()

	root := a.rootCommand()
	root.SetArgs(normalizeHelpArgs(args))
	root.SetIn(a.stdin)
	root.SetOut(a.stdout)
	root.SetErr(a.stderr)

	ctx, signals := signalContext(context.Background())
	a.signals = signals
	defer signals.stop()
	root.SetContext(ctx)

	origTier := matrix.ActiveTier()
	defer matrix.SetTier(origTier)

	executed, err := root.ExecuteC()
	if err == nil {
		return exitOK
	}
	return a.renderError(executed, err)
}

// normalizeHelpArgs lets --help / -h succeed even when accompanied by invalid
// flags or missing arguments.
func normalizeHelpArgs(args []string) []string {
	helpIdx := -1
	skipVal := false
	for i, arg := range args {
		if skipVal {
			skipVal = false
			continue
		}
		if arg == "--" {
			break
		}
		if arg == "--help" || arg == "-h" {
			helpIdx = i
			break
		}
		if strings.HasPrefix(arg, "-") && !strings.Contains(arg, "=") && takesValueHint(arg) {
			skipVal = true
		}
	}
	if helpIdx < 0 {
		// Cobra reads os.Args when given nil, including the host program’s arguments.
		return append([]string{}, args...)
	}
	// Preserve command path words before --help while dropping potentially
	// malformed flag tokens so Cobra displays the target command's help.
	var cmdWords []string
	skipNext := false
	for i := 0; i < helpIdx; i++ {
		tok := args[i]
		if skipNext {
			skipNext = false
			continue
		}
		if strings.HasPrefix(tok, "-") {
			if !strings.Contains(tok, "=") && takesValueHint(tok) {
				skipNext = true
			}
			continue
		}
		cmdWords = append(cmdWords, tok)
	}
	return append(cmdWords, "--help")
}

func takesValueHint(flag string) bool {
	switch flag {
	case "-c", "--config", "-m", "--model", "-w", "--workers", "--tier", "--color",
		"--text", "--context", "--mask", "--mask-style", "--mask-open", "--mask-close",
		"--reject-label", "--allow-label", "--dir", "--base-url", "--timeout",
		"--path", "--editor", "--iterations", "--warmup", "--concurrent", "--input",
		"--concurrency":
		return true
	default:
		return false
	}
}

func (a *App) getenv(name string) string {
	if a.env == nil {
		return ""
	}
	return a.env(name)
}

func (a *App) diagf(level int, format string, args ...any) {
	if a.globals.quiet || a.globals.verbose < level {
		return
	}
	fmt.Fprintf(a.stderr, format+"\n", args...)
}

func writeJSON(w io.Writer, value any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(value)
}

func newTable(w io.Writer) *tabwriter.Writer {
	return tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
}
