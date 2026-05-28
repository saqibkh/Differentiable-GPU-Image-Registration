#!/usr/bin/env bash
# CS179 CPU Demo runner.
# Builds the project, runs the cpu_demo binary, runs ctest, and (if ffmpeg is
# available) encodes the captured iteration frames to MP4.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
OUT_DIR="$REPO_ROOT/cpu_demo_out"
FRAMES_DIR="$OUT_DIR/frames"
VIDEO_PATH="$OUT_DIR/cpu_demo.mp4"

echo "[cpu_demo] Configuring CMake at $BUILD_DIR ..."
cmake -S "$REPO_ROOT" -B "$BUILD_DIR"

echo "[cpu_demo] Building all targets (cpu_demo + tests + tools) ..."
cmake --build "$BUILD_DIR"

echo "[cpu_demo] Running cpu_demo (writes outputs to $OUT_DIR) ..."
rm -rf "$OUT_DIR"
"$BUILD_DIR/cpu_demo" --out "$OUT_DIR"

echo "[cpu_demo] Running full ctest suite ..."
ctest --test-dir "$BUILD_DIR" --output-on-failure

if command -v ffmpeg >/dev/null 2>&1; then
  echo "[cpu_demo] Encoding frames to $VIDEO_PATH ..."
  "$SCRIPT_DIR/make_video.sh" "$FRAMES_DIR" "$VIDEO_PATH" 12 6
  echo "[cpu_demo] Video written: $VIDEO_PATH"
else
  echo "[cpu_demo] ffmpeg not found on PATH; skipping video encode."
  echo "[cpu_demo] Install ffmpeg and rerun, or invoke:"
  echo "           $SCRIPT_DIR/make_video.sh \"$FRAMES_DIR\" \"$VIDEO_PATH\" 12 6"
fi

echo "[cpu_demo] DONE. Outputs in $OUT_DIR"
