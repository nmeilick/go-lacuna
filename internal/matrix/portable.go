//go:build (!amd64 && !arm64) || purego

package matrix

func detectBackend() backend { return scalarBackend() }

func supportedTiers() []Tier { return []Tier{TierScalar} }

func backendForTier(t Tier) (backend, bool) {
	if t == TierScalar {
		return scalarBackend(), true
	}
	return backend{}, false
}
