package cli

import (
	"fmt"
	"runtime"

	"github.com/spf13/cobra"

	"github.com/nmeilick/go-lacuna/internal/buildinfo"
)

func (a *App) versionCommand() *cobra.Command {
	return a.command(&cobra.Command{
		Use:   "version",
		Short: "Print version and build metadata",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := a.prepare(cmd, false); err != nil {
				return err
			}
			if a.globals.json {
				return writeJSON(a.stdout, map[string]any{
					"name":    appName,
					"version": buildinfo.ModuleVersion(),
					"commit":  buildinfo.Commit,
					"date":    buildinfo.Date,
					"go":      runtime.Version(),
					"arch":    runtime.GOOS + "/" + runtime.GOARCH,
				})
			}
			fmt.Fprintf(a.stdout, "%s %s (%s, %s)\n", appName, buildinfo.ModuleVersion(), buildinfo.Commit, buildinfo.Date)
			return nil
		},
	})
}
