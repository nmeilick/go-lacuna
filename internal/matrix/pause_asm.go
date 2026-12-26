//go:build (amd64 || arm64) && !purego

package matrix

//go:noescape
func cpuPause()
