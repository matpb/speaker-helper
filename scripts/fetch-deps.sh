#!/usr/bin/env bash
# Fetches the pinned sherpa-onnx shared libraries (ONNX Runtime included) into a local cache. The only place that downloads.
set -euo pipefail
NAME=sherpa-onnx-v2.0.3-linux-x64-shared-no-tts-lib
URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/$NAME.tar.bz2"
SHA256=7e8dcc277dfab8efdb4a3461df46983fa565a95313732ecb4ae1682f0b3ff58d
DIR="${SH_DEPS_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/speaker-helper}"
ARCHIVE="${DIR:?}/$NAME.tar.bz2"
mkdir -p "$DIR"

sum() { sha256sum "$1" | cut -d' ' -f1; }

if [ -f "$ARCHIVE" ] && [ "$(sum "$ARCHIVE")" = "$SHA256" ]; then
  echo "fetch-deps: $NAME.tar.bz2 already present and verified"
else
  rm -f "$ARCHIVE.part"
  echo "fetch-deps: downloading $URL"
  curl --fail --location --silent --show-error --output "$ARCHIVE.part" "$URL"
  got=$(sum "$ARCHIVE.part")
  if [ "$got" != "$SHA256" ]; then
    rm -f "$ARCHIVE.part"
    echo "fetch-deps: SHA-256 mismatch: expected $SHA256, got $got" >&2
    exit 1
  fi
  mv "$ARCHIVE.part" "$ARCHIVE"
fi

EXTRACTED="${DIR:?}/${NAME:?}"
if [ -f "$EXTRACTED/lib/libsherpa-onnx-c-api.so" ] && [ -f "$EXTRACTED/lib/libonnxruntime.so" ]; then
  echo "fetch-deps: $EXTRACTED already extracted"
else
  rm -rf "$EXTRACTED"
  tar -xjf "$ARCHIVE" -C "$DIR"
  echo "fetch-deps: extracted to $EXTRACTED"
fi
