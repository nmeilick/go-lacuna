package lacunacli_test

import (
	"bytes"
	"slices"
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
		for _, args := range [][]string{{"-j", "scna"}, {"model", "verfy"}} {
			if code := run(args...); code != 2 || out.Len() != 0 || !strings.Contains(diag.String(), name) {
				t.Fatalf("%s %v: status %d, stdout %q, stderr %q", name, args, code, out.String(), diag.String())
			}
		}
		if code := run("scan", "--bad-flag"); code != 2 || out.Len() != 0 || !strings.Contains(diag.String(), name+" scan --help") {
			t.Fatalf("%s usage error: status %d, stdout %q, stderr %q", name, code, out.String(), diag.String())
		}
	}
}

func TestComplete(t *testing.T) {
	if got := lacunacli.Complete([]string{"-j", "model", "lab"}); !slices.Equal(got, []string{"labels"}) {
		t.Fatalf("model subcommands: %v", got)
	}
	if got := lacunacli.Complete([]string{"scan", "--text", "sample", "--bad", "--"}); len(got) != 0 {
		t.Fatalf("unexpected completions for invalid flags: %v", got)
	}
	flags := lacunacli.Complete([]string{"scan", "--"})
	if !slices.Contains(flags, "--context") || slices.Contains(flags, "--json") {
		t.Fatalf("scan flags: %v", flags)
	}
	for _, flag := range flags {
		if !strings.HasPrefix(flag, "--") {
			t.Fatalf("unexpected completion %q", flag)
		}
	}
}
