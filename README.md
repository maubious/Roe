# RoeLib

RoeLib is a GPU reinforcement learning trainer and environment suite for AMD ROCm (HIP) and NVIDIA CUDA.

## Requirements

- `g++` (C++17)
- `hipcc` (ROCm) or `nvcc` (CUDA)
- Raylib (optional, for `play` and `--render`; auto-detected via `pkg-config` or `/usr`, `/usr/local`, `~/.local`, or set `RAYLIB_DIR`)

## Quick Start

Build a single environment binary or all of them:

```bash
./build.sh breakout
./build.sh --all
```

Train, evaluate, or play interactively:

```bash
./roe train --env=breakout
./roe eval --env=breakout
./roe play --env=breakout
```

Override config values on the command line or inspect defaults:

```bash
./roe train --env=breakout --train.total_steps=10000000
./roe train --env=breakout --dump-config
./roe --help
```

## Environments

`backburn`, `balatro`, `boxoban`, `breakout`, `cartpole`, `coast`, `fold`, `g2048`, `hazard`, `maze`, `pacman`, `pong`, `ridge`, `sling`, `switchyard`, `tetris`.
