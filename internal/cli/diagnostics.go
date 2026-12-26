package cli

import (
	"errors"
	"fmt"
	"strings"

	"github.com/spf13/cobra"
)

type cliError struct {
	code int
	msg  string
	hint string
	err  error
}

func (e *cliError) Error() string {
	if e.msg != "" {
		return e.msg
	}
	if e.err != nil {
		return e.err.Error()
	}
	return "command failed"
}

func (e *cliError) Unwrap() error { return e.err }

func newUsageError(msg, hint string) error {
	return &cliError{code: exitError, msg: msg, hint: hint}
}

func newRunError(msg, hint string, err error) error {
	return &cliError{code: exitError, msg: msg, hint: hint, err: err}
}

func newExitError(code int) error {
	return &cliError{code: code}
}

func (a *App) flagError(cmd *cobra.Command, err error) error {
	if err == nil {
		return nil
	}
	hint := fmt.Sprintf("run %q for usage", cmd.CommandPath()+" --help")
	if cmd.HasParent() {
		hint += fmt.Sprintf(". For global options, run %q and put them before the command", a.name+" --help")
	}
	return &cliError{
		code: exitError,
		msg:  err.Error(),
		hint: hint,
		err:  err,
	}
}

func (a *App) renderError(cmd *cobra.Command, err error) int {
	if a.signals != nil && a.signals.interrupted() {
		fmt.Fprintln(a.stderr, "interrupted")
		return exitInterrupted
	}
	var ce *cliError
	if errors.As(err, &ce) {
		if ce.msg == "" && ce.err == nil {
			return ce.code
		}
		st := styles{enabled: a.stderrColor()}
		msg := ce.msg
		if ce.err != nil && ce.msg != "" && !strings.Contains(ce.msg, ce.err.Error()) {
			msg = ce.msg + ": " + ce.err.Error()
		}
		fmt.Fprintf(a.stderr, "%s %s\n", st.errorLabel("error:"), msg)
		if ce.hint != "" {
			fmt.Fprintf(a.stderr, "%s %s\n", st.hintLabel("hint:"), ce.hint)
		}
		return ce.code
	}

	st := styles{enabled: a.stderrColor()}
	fmt.Fprintf(a.stderr, "%s %s\n", st.errorLabel("error:"), err.Error())
	if cmd != nil && strings.Contains(err.Error(), "unknown command") {
		fmt.Fprintf(a.stderr, "%s run %q to list commands\n", st.hintLabel("hint:"), a.name+" --help")
	}
	return exitError
}
