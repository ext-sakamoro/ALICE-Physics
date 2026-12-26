#!/usr/bin/env bash
# The room of the step in doubles for a gathered block, in the build a page loads; needs node and the target wasm32-wasip1.
set -euo pipefail
mkdir -p out
cargo build --release --example fluid_room --target wasm32-wasip1
cat > run-room.mjs <<'JS'
import { WASI } from 'node:wasi';
import { readFile } from 'node:fs/promises';
const wasi = new WASI({ version: 'preview1', args: ['room', ...process.argv.slice(3)], returnOnExit: true });
const made = await WebAssembly.instantiate(await WebAssembly.compile(await readFile(process.argv[2])), wasi.getImportObject());
process.exitCode = wasi.start(made);
JS
for words in "type 58" "type 75" "type 85" "fixed 1"; do
  echo "RUN $words"
  # shellcheck disable=SC2086
  node run-room.mjs target/wasm32-wasip1/release/examples/fluid_room.wasm $words
done | tee out/room.txt
# type: the first line, made, settled, away, made at rest, rest, and six parts four times; fixed: three
test "$(grep -c '^ROOM' out/room.txt)" = $((3 * 31 + 3))
test "$(grep -c '^SHAPE' out/room.txt)" = $((3 * 26))
test "$(grep -c '^PAGES' out/room.txt)" = 3
