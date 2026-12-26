// Package lacunacli runs the standalone Lacuna command tree inside another CLI.
package lacunacli

import (
	"io"

	"github.com/nmeilick/go-lacuna/internal/cli"
)

// Run executes the CLI and returns its exit status. Name is the command path
// shown in help and diagnostics. Pass the arguments after that path in args.
// Run owns process signals and CPU tier selection for the invocation. Call it
// from the main command dispatcher before starting other work.
func Run(name string, args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	return cli.NewApp(name, stdin, stdout, stderr).Run(args)
}

// Complete returns plain shell completion candidates for the arguments after
// the command path. The last argument is the current word, possibly empty.
func Complete(args []string) []string {
	return cli.Complete(args)
}
