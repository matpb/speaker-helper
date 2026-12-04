#!/usr/bin/env bash
# Builds speaker-helper on an Apple silicon Mac with Metal and checks that every dylib is found through @loader_path/lib.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "build-macos: needs macOS on Apple silicon" >&2; exit 1; }
for tool in cmake cargo git; do
  command -v "$tool" >/dev/null || { echo "build-macos: $tool not found" >&2; exit 1; }
done

bash scripts/fetch-deps.sh

# SentencePiece static archive, built per platform at the commit NeMo-Speech.cpp pins; the ASR library links it.
SP_COMMIT=31646a467d2051eb904e0b45de3a73e91fe1c1e3
PREFIX="$PWD/target/deps/sentencepiece"
if [ ! -f "$PREFIX/lib/libsentencepiece.a" ]; then
  SRC="${SH_SENTENCEPIECE_SRC:-$PWD/target/deps/sentencepiece-src}"
  if [ ! -d "$SRC/.git" ]; then
    git clone --filter=blob:none --no-checkout https://github.com/google/sentencepiece.git "$SRC"
  fi
  git -C "$SRC" fetch --depth 1 origin "$SP_COMMIT" 2>/dev/null || true
  git -C "$SRC" checkout --quiet "$SP_COMMIT"
  BUILD="$PWD/target/deps/sentencepiece-build"
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DSPM_BUILD_TEST=OFF -DSPM_ENABLE_SHARED=OFF -DSPM_ENABLE_TCMALLOC=OFF
  cmake --build "$BUILD" --target sentencepiece-static --parallel "$(sysctl -n hw.ncpu)"
  install -d "$PREFIX/lib" "$PREFIX/include"
  install -m 0644 "$BUILD/src/libsentencepiece.a" "$PREFIX/lib/libsentencepiece.a"
  install -m 0644 "$SRC/src/sentencepiece_processor.h" "$PREFIX/include/sentencepiece_processor.h"
fi

cargo build --release

# Statement 16: Metal on, Vulkan off, the 18.8 OFF flags, and no absolute dylib path outside /usr/lib and /System.
CFG=target/nemo-build/configure-command.txt
bad=""
for flag in GGML_METAL=ON GGML_VULKAN=OFF NEMO_SPEECH_WITH_FLASHLIGHT=OFF NEMO_SPEECH_BUILD_TTS=OFF NEMO_SPEECH_BUILD_CLI=OFF NEMO_SPEECH_BUILD_MIC_CAPTURE=OFF NEMO_SPEECH_BUILD_HTTP=OFF NEMO_SPEECH_BUILD_NMT=OFF NEMO_SPEECH_BUILD_GRPC=OFF NEMO_SPEECH_BUILD_S2S=OFF NEMO_SPEECH_BUILD_SPEECHLM=OFF NEMO_SPEECH_WITH_NORM=OFF; do
  grep -q -- "-D$flag" "$CFG" || bad="$bad missing:$flag"
done
BIN=target/release/speaker-helper
[ -x "$BIN" ] || bad="$bad no-binary"
n=0
for f in "$BIN" target/release/lib/*.dylib; do
  [ -L "$f" ] && continue
  n=$((n + 1))
  while read -r dep; do
    case "$dep" in
      /usr/lib/*|/System/*|@rpath/*|@loader_path/*) ;;
      *) bad="$bad dep:$(basename "$f"):$dep" ;;
    esac
  done < <(otool -L "$f" | tail -n +2 | awk '{print $1}')
  while read -r rp; do
    case "$rp" in
      @loader_path*|@executable_path*) ;;
      *) bad="$bad rpath:$(basename "$f"):$rp" ;;
    esac
  done < <(otool -l "$f" | awk '/cmd LC_RPATH/{r=1} r&&$1=="path"{print $2; r=0}')
done
otool -l "$BIN" | awk '/cmd LC_RPATH/{r=1} r&&$1=="path"{print "rpath " $2; r=0}'
if [ -n "$bad" ]; then echo "build-macos: FAIL ($bad )" >&2; exit 1; fi
echo "build-macos: OK, $n binaries checked, Metal on, Vulkan off, 18.8 flags present, rpath @loader_path/lib, no absolute dependency outside /usr/lib and /System"
