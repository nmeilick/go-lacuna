package cli

import (
	"io"
	"os"
	"strings"

	"golang.org/x/term"
)

type styles struct {
	enabled bool
}

func defaultColorMode(getenv func(string) string) string {
	if v := strings.TrimSpace(getenv("LACUNA_COLOR")); v != "" {
		return v
	}
	return "auto"
}

func (a *App) isTTY(w io.Writer) bool {
	f, ok := w.(*os.File)
	return ok && term.IsTerminal(int(f.Fd()))
}

func (a *App) stdinIsTTY() bool {
	f, ok := a.stdin.(*os.File)
	return ok && term.IsTerminal(int(f.Fd()))
}

func (a *App) streamColor(w io.Writer, machine bool) bool {
	mode := a.effective.Color
	if mode == "" {
		mode = a.globals.color
	}
	switch mode {
	case "always":
		return true
	case "never":
		return false
	default:
		if machine {
			return false
		}
		if strings.TrimSpace(a.getenv("NO_COLOR")) != "" || strings.EqualFold(strings.TrimSpace(a.getenv("TERM")), "dumb") {
			return false
		}
		return a.isTTY(w)
	}
}

func (a *App) stderrColor() bool { return a.streamColor(a.stderr, false) }
func (a *App) stdoutColor() bool { return a.streamColor(a.stdout, a.globals.json) }

func (s styles) wrap(code, text string) string {
	if !s.enabled || text == "" {
		return text
	}
	return code + text + "\x1b[0m"
}

func (s styles) errorLabel(text string) string { return s.wrap("\x1b[1;31m", text) }
func (s styles) hintLabel(text string) string  { return s.wrap("\x1b[2m", text) }
func (s styles) ok(text string) string         { return s.wrap("\x1b[32m", text) }
func (s styles) warn(text string) string       { return s.wrap("\x1b[33m", text) }
func (s styles) heading(text string) string    { return s.wrap("\x1b[1m", text) }
