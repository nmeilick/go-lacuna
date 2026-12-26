package buildinfo

import "runtime/debug"

var (
	Version = "dev"
	Commit  = "unknown"
	Date    = "unknown"
)

// ModuleVersion reports the release even when another binary embeds Lacuna
// without the linker flags used by the standalone build.
func ModuleVersion() string {
	if Version != "dev" {
		return Version
	}
	const path = "github.com/nmeilick/go-lacuna"
	if info, ok := debug.ReadBuildInfo(); ok {
		if info.Main.Path == path && info.Main.Version != "" && info.Main.Version != "(devel)" {
			return info.Main.Version
		}
		for _, dep := range info.Deps {
			if dep.Path == path && dep.Replace == nil && dep.Version != "" {
				return dep.Version
			}
		}
	}
	return Version
}
