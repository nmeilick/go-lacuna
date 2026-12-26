package main

import (
	"os"

	_ "time/tzdata"

	_ "golang.org/x/crypto/x509roots/fallback"

	"github.com/nmeilick/go-lacuna/internal/cli"
)

func main() {
	os.Exit(cli.Main(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}
