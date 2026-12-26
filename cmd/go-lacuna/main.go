package main

import (
	"os"

	_ "time/tzdata"

	_ "golang.org/x/crypto/x509roots/fallback"

	"github.com/nmeilick/go-lacuna/lacunacli"
)

func main() {
	os.Exit(lacunacli.Run("go-lacuna", os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}
