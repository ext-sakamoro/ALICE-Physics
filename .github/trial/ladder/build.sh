#!/bin/sh
set -e
rustup toolchain install stable --profile minimal --no-self-update
cc -O3 -mcpu=native -fno-stack-protector -Wall -c -o pieces.o .github/trial/ladder/pieces.c
rustc +stable --edition 2021 -O -C link-arg=pieces.o -C link-arg=-lm -o ladder .github/trial/ladder/ladder.rs
./ladder angles
