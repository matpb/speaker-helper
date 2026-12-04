#!/usr/bin/env bash
# Fetches the pinned sherpa-onnx shared libraries (ONNX Runtime included) into a local cache. The only place that downloads.
# Argument `windows` also fetches Vulkan-Headers and builds the import library from scripts/vulkan-win64/vulkan-1.def.
set -euo pipefail
cd "$(dirname "$0")/.."
TARGET="${1:-${SH_TARGET:-native}}"
if [ "$TARGET" = native ]; then
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) TARGET=linux ;;
    Darwin-arm64) TARGET=macos ;;
    *) echo "fetch-deps: no pinned archive for $(uname -s) $(uname -m)" >&2; exit 1 ;;
  esac
fi
case "$TARGET" in
  linux)
    NAME=sherpa-onnx-v2.0.3-linux-x64-shared-no-tts-lib
    SHA256=7e8dcc277dfab8efdb4a3461df46983fa565a95313732ecb4ae1682f0b3ff58d
    CHECK="lib/libsherpa-onnx-c-api.so lib/libonnxruntime.so" ;;
  macos)
    NAME=sherpa-onnx-v2.0.3-osx-arm64-shared-no-tts-lib
    SHA256=fb8854a17d2abd0704217da577a555a6b4b949f509f54f6e5386ded7c74b8818
    CHECK="lib/libsherpa-onnx-c-api.dylib lib/libonnxruntime.dylib" ;;
  windows)
    NAME=sherpa-onnx-v2.0.3-win-x64-shared-MT-Release-no-tts
    SHA256=e1536db1fcd1dde829f3cf26dfdbf60909aee6984983f6cd16b03b1352ac43fc
    CHECK="lib/sherpa-onnx-c-api.dll lib/onnxruntime.dll lib/onnxruntime_providers_shared.dll" ;;
  *) echo "fetch-deps: unknown target $TARGET (linux, macos, windows)" >&2; exit 1 ;;
esac
URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/$NAME.tar.bz2"
DIR="${SH_DEPS_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/speaker-helper}"
ARCHIVE="${DIR:?}/$NAME.tar.bz2"
mkdir -p "$DIR"

sum() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# download URL DEST SHA256: fetches only when DEST is missing or has the wrong digest.
download() {
  local url=$1 dest=$2 want=$3 got
  if [ -f "$dest" ] && [ "$(sum "$dest")" = "$want" ]; then
    echo "fetch-deps: $(basename "$dest") already present and verified"
    return
  fi
  rm -f "$dest.part"
  echo "fetch-deps: downloading $url"
  curl --fail --location --silent --show-error --output "$dest.part" "$url"
  got=$(sum "$dest.part")
  if [ "$got" != "$want" ]; then
    rm -f "$dest.part"
    echo "fetch-deps: SHA-256 mismatch: expected $want, got $got" >&2
    exit 1
  fi
  mv "$dest.part" "$dest"
}

download "$URL" "$ARCHIVE" "$SHA256"

EXTRACTED="${DIR:?}/${NAME:?}"
present=1
for f in $CHECK; do [ -f "$EXTRACTED/$f" ] || present=0; done
if [ "$present" = 1 ]; then
  echo "fetch-deps: $EXTRACTED already extracted"
else
  rm -rf "$EXTRACTED"
  tar -xjf "$ARCHIVE" -C "$DIR"
  echo "fetch-deps: extracted to $EXTRACTED"
fi

if [ "$TARGET" = windows ]; then
  VH_TAG=v1.3.275
  VH_SHA256=7161da645dbd33fd4ea61eec08e0d77389a640010acbf4afc00234f84df9b314
  SDK="$DIR/vulkan-win64"
  download "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/$VH_TAG.tar.gz" "$DIR/Vulkan-Headers-$VH_TAG.tar.gz" "$VH_SHA256"
  if [ ! -f "$SDK/include/vulkan/vulkan.h" ]; then
    tmp=$(mktemp -d)
    tar -xzf "$DIR/Vulkan-Headers-$VH_TAG.tar.gz" -C "$tmp"
    rm -rf "$SDK/include"
    mkdir -p "$SDK/include"
    cp -R "$tmp/Vulkan-Headers-${VH_TAG#v}/include/." "$SDK/include/"
    rm -rf "$tmp"
  fi
  command -v llvm-dlltool >/dev/null || { echo "fetch-deps: llvm-dlltool not found (dnf install llvm / brew install llvm)" >&2; exit 1; }
  mkdir -p "$SDK/lib"
  llvm-dlltool -m i386:x86-64 -d scripts/vulkan-win64/vulkan-1.def -l "$SDK/lib/vulkan-1.lib"
  echo "fetch-deps: Vulkan-Headers $VH_TAG and the import library are in $SDK"
fi
