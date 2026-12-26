package lacunacli_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/nmeilick/go-lacuna/lacunacli"
)

func TestCommandPaths(t *testing.T) {
	for _, name := range []string{"example lacuna", "go-lacuna"} {
		var out, diag bytes.Buffer
		run := func(args ...string) int {
			out.Reset()
			diag.Reset()
			return lacunacli.Run(name, args, strings.NewReader(""), &out, &diag)
		}
		if code := run(); code != 0 || !strings.Contains(out.String(), name+" scan") || diag.Len() != 0 {
			t.Fatalf("%s without arguments: status %d, stdout %q, stderr %q", name, code, out.String(), diag.String())
		}
		if code := run("scan", "--bad-flag"); code != 2 || out.Len() != 0 || !strings.Contains(diag.String(), name+" scan --help") {
			t.Fatalf("%s usage error: status %d, stdout %q, stderr %q", name, code, out.String(), diag.String())
		}
	}
}
