# Tiny-WarpGrid Makefile
# Powered by cg-lab/warpgrid (https://github.com/cglab-public/warpgrid)
SHELL := /usr/bin/env bash
WARPGRID_DIR ?= ../warpgrid
SIMD_FLAGS ?= -march=armv8-a -mtune=cortex-a53
DOCKER_TAG ?= tiny-warpgrid:arm64

.PHONY: help test demo check-schema build-arm64-docker build-arm64-native bench-dogfood

help:
	@echo "Tiny-WarpGrid targets:"
	@echo "  make test                Run all unit tests (stdlib only, no hardware required)"
	@echo "  make demo                Run interactive offline agent router demo"
	@echo "  make check-schema        Validate JSON schema grammar subset for warpgrid-nocuda"
	@echo "  make build-arm64-docker  Cross-compile ARMv8.0-A NEON Docker image (requires WARPGRID_DIR)"
	@echo "  make build-arm64-native  Native ARM64 build directly on your SBC"
	@echo "  make bench-dogfood       Run live 20-prompt PT-BR/EN JSON+Schema+Tool benchmark"

test:
	python3 -m unittest discover -s tests -p 'test_*.py' -v

demo:
	python3 agent/router.py demo

check-schema:
	python3 agent/router.py check-schema

build-arm64-docker:
	@test -d "$(WARPGRID_DIR)/src" || { echo "Set WARPGRID_DIR=/path/to/warpgrid (clone https://github.com/cglab-public/warpgrid)"; exit 1; }
	docker buildx build --platform linux/arm64 \
		--build-context warpgrid="$(WARPGRID_DIR)" \
		--build-arg SIMD_FLAGS="$(SIMD_FLAGS)" \
		-f deploy/Dockerfile.arm64 \
		-t "$(DOCKER_TAG)" --load deploy

build-arm64-native:
	@test -d "$(WARPGRID_DIR)/src" || { echo "Set WARPGRID_DIR=/path/to/warpgrid"; exit 1; }
	$(MAKE) -C "$(WARPGRID_DIR)" NO_CUDA=1 NOCUDA_SIMD_FLAGS="$(SIMD_FLAGS)" warpgrid-nocuda

bench-dogfood:
	python3 scripts/bench_dogfood.py
