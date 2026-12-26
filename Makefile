BINARY := go-lacuna
PKG_BUILDINFO := github.com/nmeilick/go-lacuna/internal/buildinfo
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
COMMIT ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
DATE ?= $(shell date -u +%Y-%m-%dT%H:%M:%SZ)
LDFLAGS := -s -w -X $(PKG_BUILDINFO).Version=$(VERSION) -X $(PKG_BUILDINFO).Commit=$(COMMIT) -X $(PKG_BUILDINFO).Date=$(DATE)

.PHONY: help build install test test-race vet check clean

help:
	@printf "Targets:\n"
	@printf "  build       Build static ./bin/$(BINARY) binary\n"
	@printf "  install     Install $(BINARY) into GOBIN / GOPATH/bin\n"
	@printf "  test        Run Go tests (set LACUNA_MODEL_DIR for model tests)\n"
	@printf "  test-race   Run Go tests with the race detector\n"
	@printf "  vet         Run go vet for amd64 and arm64\n"
	@printf "  check       Run gofmt check, vet, tests, and purego tests\n"
	@printf "  clean       Remove ./bin\n"

build:
	CGO_ENABLED=0 GOFLAGS=-trimpath go build -ldflags "$(LDFLAGS)" -o bin/$(BINARY) ./cmd/go-lacuna

install:
	CGO_ENABLED=0 GOFLAGS=-trimpath go install -ldflags "$(LDFLAGS)" ./cmd/go-lacuna

test:
	go test -count=1 ./...

test-race:
	CGO_ENABLED=1 go test -race -count=1 ./...

vet:
	go vet ./...
	GOARCH=arm64 go vet ./...

check:
	@test -z "$$(gofmt -l .)" || { echo "unformatted files:"; gofmt -l .; exit 1; }
	$(MAKE) vet
	$(MAKE) test
	go test -tags purego -count=1 ./...

clean:
	rm -rf bin
