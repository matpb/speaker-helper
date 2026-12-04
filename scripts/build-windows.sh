#!/usr/bin/env bash
# Cross builds speaker-helper.exe for Windows x64 from Linux with cargo-xwin (clang-cl, lld-link, static CRT), NeMo-Speech.cpp
# with Vulkan, the pinned sherpa-onnx Windows archive and the pinned Vulkan-Headers. Collects the DLLs next to the exe and lists them.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
TARGET=x86_64-pc-windows-msvc
OUT="target/$TARGET/release"

for tool in cargo-xwin clang-cl lld-link llvm-lib llvm-dlltool llvm-readobj cmake ninja glslc git gcc g++ curl; do
  command -v "$tool" >/dev/null || { echo "build-windows: $tool not found" >&2; exit 1; }
done
rustup target list --installed | grep -qx "$TARGET" || { echo "build-windows: run rustup target add $TARGET" >&2; exit 1; }

bash scripts/fetch-deps.sh windows

# cargo-xwin writes its CMake toolchain file (SDK and CRT paths, clang-cl) when it prints the environment.
TOOLCHAIN=$(cargo xwin env --target "$TARGET" | sed -n 's/^export CMAKE_TOOLCHAIN_FILE_x86_64_pc_windows_msvc="\(.*\)";$/\1/p')
[ -f "$TOOLCHAIN" ] || { echo "build-windows: cargo xwin produced no CMake toolchain file" >&2; exit 1; }

# SentencePiece static archive for the target, at the commit NeMo-Speech.cpp pins; the ASR library links it. Static CRT.
SP_COMMIT=31646a467d2051eb904e0b45de3a73e91fe1c1e3
PREFIX="$PWD/target/$TARGET/deps/sentencepiece"
if [ ! -f "$PREFIX/lib/sentencepiece.lib" ]; then
  SRC="${SH_SENTENCEPIECE_SRC:-$PWD/target/deps/sentencepiece-src}"
  if [ ! -d "$SRC/.git" ]; then
    git clone --filter=blob:none --no-checkout https://github.com/google/sentencepiece.git "$SRC"
  fi
  git -C "$SRC" fetch --depth 1 origin "$SP_COMMIT" 2>/dev/null || true
  git -C "$SRC" checkout --quiet "$SP_COMMIT"
  BUILD="$PWD/target/$TARGET/deps/sentencepiece-build"
  rm -rf "$BUILD"
  cmake -G Ninja -S "$SRC" -B "$BUILD" -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DCMAKE_C_FLAGS_RELEASE="/MT /O2 /Ob2 /DNDEBUG" -DCMAKE_CXX_FLAGS_RELEASE="/MT /O2 /Ob2 /DNDEBUG" \
    -DSPM_BUILD_TEST=OFF -DSPM_ENABLE_SHARED=OFF -DSPM_ENABLE_TCMALLOC=OFF
  cmake --build "$BUILD" --target sentencepiece-static --parallel "$(nproc)"
  install -d "$PREFIX/lib" "$PREFIX/include"
  lib=$(find "$BUILD/src" -maxdepth 1 \( -name sentencepiece.lib -o -name libsentencepiece.a -o -name sentencepiece-static.lib \) | head -1)
  [ -n "$lib" ] || { echo "build-windows: no SentencePiece archive in $BUILD/src" >&2; exit 1; }
  install -m 0644 "$lib" "$PREFIX/lib/sentencepiece.lib"
  install -m 0644 "$SRC/src/sentencepiece_processor.h" "$PREFIX/include/sentencepiece_processor.h"
fi

# A release exe without a static CRT dies with 0xC0000135 unless the VC++ redistributable is installed.
export RUSTFLAGS="-C target-feature=+crt-static"
export SH_GLSLC="$(command -v glslc)"
cargo xwin build --release --target "$TARGET"

# Statement 21: Vulkan on, Metal off, the 18.8 OFF flags, static CRT, every DLL beside the exe, no VC++ runtime.
CFG="target/$TARGET/nemo-build/configure-command.txt"
EXE="$OUT/speaker-helper.exe"
bad=""
for flag in GGML_VULKAN=ON NEMO_SPEECH_WITH_FLASHLIGHT=OFF NEMO_SPEECH_BUILD_TTS=OFF NEMO_SPEECH_BUILD_CLI=OFF NEMO_SPEECH_BUILD_MIC_CAPTURE=OFF NEMO_SPEECH_BUILD_HTTP=OFF NEMO_SPEECH_BUILD_NMT=OFF NEMO_SPEECH_BUILD_GRPC=OFF NEMO_SPEECH_BUILD_S2S=OFF NEMO_SPEECH_BUILD_SPEECHLM=OFF NEMO_SPEECH_WITH_NORM=OFF CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded; do
  grep -q -- "-D$flag" "$CFG" || bad="$bad missing:$flag"
done
grep -q -- "-DGGML_METAL=ON" "$CFG" && bad="$bad metal-on"
[ -f "$EXE" ] || bad="$bad no-exe"

# Imports and delay-loaded imports of one binary.
imports() { llvm-readobj --coff-imports "$1" | sed -n 's/^  Name: \(.*\.[dD][lL][lL]\)$/\1/p'; }
delay_imports() { llvm-readobj --coff-imports "$1" | awk '/^DelayImport \{/{d=1;next} /^Import \{/{d=0} d && /^  Name: /{print $2}'; }
# Closure of the DLLs the exe needs: shipped ones sit beside it, the rest must be Windows system DLLs.
declare -A seen=()
# The helper loads these three with LoadLibraryExW when voiceprints are on, so they and their imports belong to the closure.
queue=("speaker-helper.exe")
shipped=(); system=()
for dll in onnxruntime.dll sherpa-onnx-c-api.dll onnxruntime_providers_shared.dll; do
  [ -f "$OUT/$dll" ] || bad="$bad missing-dll:$dll"
  seen[$dll]=1; shipped+=("$dll"); queue+=("$dll")
done
while [ ${#queue[@]} -gt 0 ]; do
  cur=${queue[0]}; queue=("${queue[@]:1}")
  while read -r dll; do
    [ -n "$dll" ] || continue
    key=$(echo "$dll" | tr 'A-Z' 'a-z')
    [ -n "${seen[$key]:-}" ] && continue
    seen[$key]=1
    if [ -f "$OUT/$dll" ]; then shipped+=("$dll"); queue+=("$dll"); else system+=("$dll"); fi
  done < <(imports "$OUT/$cur" | tr -d '\r')
done
# DLLs left by an earlier build layout are not part of this one.
for f in "$OUT"/*.dll; do
  case " ${shipped[*]} " in *" $(basename "$f") "*) ;; *) rm -f "$f" ;; esac
done
for f in "$EXE" "${shipped[@]/#/$OUT/}"; do
  if imports "$f" | grep -qiE '^(msvcp|vcruntime|vcomp|msvcr|concrt|ucrtbase|api-ms-win-crt)'; then bad="$bad vc-runtime:$(basename "$f")"; fi
done
echo "--- DLLs shipped next to $EXE:"
printf '    %s\n' "${shipped[@]}" | sort -u
echo "--- system DLLs imported (all must resolve inside C:\\Windows):"
printf '    %s\n' "${system[@]}" | sort -u
delayed=$(delay_imports "$EXE" | tr -d '\r' | sort -u | tr '\n' ' ')
echo "    (delay loaded, absent on a machine without a GPU driver, the exe still starts: ${delayed:-none})"
printf '%s\n' "${system[@]}" | sort -u > "$OUT/system-dlls.txt"
printf '%s\n' "${shipped[@]}" | sort -u > "$OUT/shipped-dlls.txt"
if [ -n "$bad" ]; then echo "build-windows: FAIL ($bad )" >&2; exit 1; fi
echo "build-windows: OK, $EXE with $(sort -u "$OUT/shipped-dlls.txt" | wc -l) DLLs beside it, Vulkan on, Metal off, 18.8 flags present, static CRT (no VC++ runtime import)"
