#!/usr/bin/env bash
# Fetches the pinned sherpa-onnx shared libraries (ONNX Runtime included) into a local cache. The only place that downloads.
set -euo pipefail
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    NAME=sherpa-onnx-v2.0.3-linux-x64-shared-no-tts-lib
    SHA256=7e8dcc277dfab8efdb4a3461df46983fa565a95313732ecb4ae1682f0b3ff58d
    EXT=so ;;
  Darwin-arm64)
    NAME=sherpa-onnx-v2.0.3-osx-arm64-shared-no-tts-lib
    SHA256=fb8854a17d2abd0704217da577a555a6b4b949f509f54f6e5386ded7c74b8818
    EXT=dylib ;;
  *) echo "fetch-deps: no pinned archive for $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac
URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/$NAME.tar.bz2"
DIR="${SH_DEPS_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/speaker-helper}"
ARCHIVE="${DIR:?}/$NAME.tar.bz2"
mkdir -p "$DIR"

sum() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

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
if [ -f "$EXTRACTED/lib/libsherpa-onnx-c-api.$EXT" ] && [ -f "$EXTRACTED/lib/libonnxruntime.$EXT" ]; then
  echo "fetch-deps: $EXTRACTED already extracted"
else
  rm -rf "$EXTRACTED"
  tar -xjf "$ARCHIVE" -C "$DIR"
  echo "fetch-deps: extracted to $EXTRACTED"
fi
