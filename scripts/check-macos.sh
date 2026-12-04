#!/usr/bin/env bash
# Proves done statements 1, 2, 3, 5, 9, 10, 16 and 17 on an Apple silicon Mac. Needs SH_MODEL, SH_EMBED_MODEL, SH_AMI_DIR
# (holds the three meetings), SH_REF_DIR and SH_IDENT_JSON (voiceprint reference of the two meetings); exits non-zero on any FAIL.
# Statement 2 allows Metal numerics to differ from the Vulkan bake-off: SH_TURN_TOL_FRAMES_PCT (default 2) of frames per slot.
set -u
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
for v in SH_MODEL SH_EMBED_MODEL SH_AMI_DIR SH_REF_DIR SH_IDENT_JSON; do
  if [ -z "${!v:-}" ]; then echo "check-macos.sh: $v is not set" >&2; exit 2; fi
done
export SH_MEETINGS="${SH_MEETINGS:-ES2004a,EN2002a}"
export SH_PARITY_TOL_PCT="${SH_TURN_TOL_FRAMES_PCT:-2}"
LOG=$(mktemp -d)
FAILS=0
report() { printf '%s. %s  %s\n' "$1" "$2" "$3"; [ "$2" = PASS ] || FAILS=$((FAILS + 1)); }
verdict() { [ "$1" -eq 0 ] && echo PASS || echo FAIL; }
run_tests() { local name=$1; shift; cargo test --release "$@" -- --nocapture --test-threads=1 >"$LOG/$name.log" 2>&1; }
first() { grep -o "$1" "$2" | head -1; }

if ! cargo build --release >"$LOG/build.log" 2>&1; then cat "$LOG/build.log" >&2; report 0 FAIL "cargo build --release"; exit 1; fi

# 16: the build output, re-checked here (the build script itself prints the same verdict).
bad=""
for f in target/release/speaker-helper target/release/lib/*.dylib; do
  [ -L "$f" ] && continue
  for dep in $(otool -L "$f" | tail -n +2 | awk '{print $1}'); do
    case "$dep" in /usr/lib/*|/System/*|@rpath/*|@loader_path/*) ;; *) bad="$bad $(basename "$f"):$dep" ;; esac
  done
done
rp=$(otool -l target/release/speaker-helper | awk '/cmd LC_RPATH/{r=1} r&&$1=="path"{print $2; r=0}' | tr '\n' ' ')
case "$rp" in *"@loader_path/lib"*) ;; *) bad="$bad rpath:$rp" ;; esac
grep -q -- "-DGGML_METAL=ON" target/nemo-build/configure-command.txt && grep -q -- "-DGGML_VULKAN=OFF" target/nemo-build/configure-command.txt || bad="$bad metal-flags"
nlibs=$(ls target/release/lib/*.dylib | wc -l | tr -d ' ')
report 16 "$([ -z "$bad" ] && echo PASS || echo FAIL)" "Metal on and Vulkan off in the configure line, $nlibs dylibs in target/release/lib, binary rpath $rp, no absolute dependency outside /usr/lib and /System${bad:+ ($bad )}"

run_tests protocol --test protocol; rc=$?
report 1 "$(verdict $rc)" "protocol test: $(first 'PROTOCOL lines=[0-9]*' "$LOG/protocol.log")"

run_tests parity --test bakeoff_parity; rc=$?
report 2 "$(verdict $rc)" "bake-off parity on $SH_MEETINGS: $(first 'PARITY_SUMMARY.*' "$LOG/parity.log"); per meeting: $(grep -o 'PARITY [A-Z0-9a-z]* .*' "$LOG/parity.log" | tr '\n' ';')"

run_tests errors --test errors; rc=$?
report 3 "$(verdict $rc)" "bad input tests: $(grep -c '^test .* ok$' "$LOG/errors.log") passed"

run_tests lifetime --test lifetime; rc=$?
report 5 "$(verdict $rc)" "$(first 'LIFETIME eof_to_exit_secs=[0-9.]*' "$LOG/lifetime.log"); $(first 'LIFETIME lease_final_secs=[0-9.]* exit_secs=[0-9.]*' "$LOG/lifetime.log"); $(first 'STDIN_CLOSE close_to_gone_secs=[0-9.]*' "$LOG/lifetime.log") (macOS has no parent-death signal: the lifetime is stdin EOF)"

run_tests vp --test voiceprint_parity; rc=$?
report 9 "$(verdict $rc)" "voiceprints on $SH_MEETINGS: live run $(first 'VOICEPRINT_SUMMARY.*' "$LOG/vp.log") ($(grep -c VOICEPRINT_LOW "$LOG/vp.log") vectors under 0.999, floor 0.98: Metal turns shift the cut audio); embed stage on the bake-off turns, limit 0.999: $(first 'EMBED_STAGE.*' "$LOG/vp.log")"

run_tests switch --test switch; rc=$?
report 10 "$(verdict $rc)" "switch tests: $(first 'SWITCH ok.*' "$LOG/switch.log"); $(grep -c 'SWITCH slot' "$LOG/switch.log") slots checked; ONNX Runtime absent from the process until the switch"

# 17: --device auto picks the Metal GPU, then the streaming speed on ES2004d.
run_tests forms --test device_forms; rc=$?
report 17 "$(verdict $rc)" "device forms: $(first 'DEVICE forms ok.*' "$LOG/forms.log")"
run_tests speed --test speed; rc=$?
report 17 "$(verdict $rc)" "$(first 'RTF ES2004d.*' "$LOG/speed.log") (D46 limit rtf < 0.5, first run of a process compiles Metal shaders)"

echo "logs: $LOG"
[ "$FAILS" -eq 0 ]
