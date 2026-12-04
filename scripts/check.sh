#!/usr/bin/env bash
# Proves done statements 1 to 15 and 19. Needs SH_MODEL, SH_EMBED_MODEL, SH_AMI_DIR, SH_REF_DIR, SH_OFFLINE_REF_DIR,
# SH_IDENT_NPZ and SH_REF_PYTHON; exits non-zero on any FAIL.
set -u
cd "$(dirname "$0")/.."
for v in SH_MODEL SH_EMBED_MODEL SH_AMI_DIR SH_REF_DIR SH_OFFLINE_REF_DIR SH_IDENT_NPZ SH_REF_PYTHON; do
  if [ -z "${!v:-}" ]; then echo "check.sh: $v is not set" >&2; exit 2; fi
done
LOG=$(mktemp -d)
FAILS=0
report() { # number, PASS|FAIL, detail
  printf '%s. %s  %s\n' "$1" "$2" "$3"
  [ "$2" = PASS ] || FAILS=$((FAILS + 1))
}
run_tests() { # name, cargo args...
  local name=$1; shift
  cargo test --release "$@" -- --nocapture --test-threads=1 >"$LOG/$name.log" 2>&1
  return $?
}
verdict() { [ "$1" -eq 0 ] && echo PASS || echo FAIL; }

if ! cargo build --release >"$LOG/build.log" 2>&1; then
  cat "$LOG/build.log" >&2
  report 0 FAIL "cargo build --release"
  exit 1
fi

run_tests protocol --test protocol; rc=$?
report 1 "$(verdict $rc)" "protocol test: hello, one step per 10 s frame, final, every line parsed by the MidMeeting parser rules ($(grep -o 'PROTOCOL lines=[0-9]*' "$LOG/protocol.log" | head -1))"

run_tests parity --test bakeoff_parity; rc=$?
sum=$(grep -o 'PARITY_SUMMARY.*' "$LOG/parity.log" | head -1)
report 2 "$(verdict $rc)" "bake-off parity over 16 meetings: ${sum:-no summary}; boundary limit 1 ms"

run_tests errors --test errors; rc=$?
report 3 "$(verdict $rc)" "bad input tests: $(grep -c '^test .* ok$' "$LOG/errors.log") passed"

run_tests unit --lib; rc1=$?
run_tests forms --test device_forms; rc2=$?
run_tests adm --test errors admission; rc3=$?
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] && [ $rc3 -eq 0 ]; rc=$?
report 4 "$(verdict $rc)" "device matcher unit tests, one real run per device form ($(grep -o 'DEVICE forms ok.*' "$LOG/forms.log" | head -1)), admission refusal exits 3"

run_tests lifetime --test lifetime; rc=$?
report 5 "$(verdict $rc)" "$(grep -o 'LIFETIME eof_to_exit_secs=[0-9.]*' "$LOG/lifetime.log" | head -1); $(grep -o 'LIFETIME lease_final_secs=[0-9.]* exit_secs=[0-9.]*' "$LOG/lifetime.log" | head -1); $(grep -o 'PDEATHSIG kill_to_gone_secs=[0-9.]*' "$LOG/lifetime.log" | head -1) (limit 35)"

run_tests speed --test speed; rc=$?
report 6 "$(verdict $rc)" "$(grep -o 'RTF ES2004d.*' "$LOG/speed.log" | head -1) (limit rtf < 0.5)"

# 7: licence and build hygiene
bad=""
CFG=target/nemo-build/configure-command.txt
for opt in NEMO_SPEECH_WITH_FLASHLIGHT NEMO_SPEECH_BUILD_TTS NEMO_SPEECH_BUILD_CLI NEMO_SPEECH_BUILD_MIC_CAPTURE NEMO_SPEECH_BUILD_HTTP NEMO_SPEECH_BUILD_NMT NEMO_SPEECH_BUILD_GRPC NEMO_SPEECH_BUILD_S2S NEMO_SPEECH_BUILD_SPEECHLM NEMO_SPEECH_WITH_NORM; do
  if grep -q "option($opt " third_party/NeMo-Speech.cpp/CMakeLists.txt; then
    grep -q -- "-D$opt=OFF" "$CFG" || bad="$bad missing:$opt"
  fi
done
syms=$(for f in target/release/lib/*.so*; do [ -L "$f" ] || nm -DC "$f" 2>/dev/null; done | grep -c -E 'lm::|flashlight')
[ "$syms" -eq 0 ] || bad="$bad symbols:$syms"
[ -s LICENSE ] || bad="$bad no-LICENSE"
[ -s THIRD_PARTY_NOTICES.md ] || bad="$bad no-THIRD_PARTY_NOTICES"
models=$(git ls-files | grep -c -E '\.(gguf|onnx)$')
[ "$models" -eq 0 ] || bad="$bad model-files:$models"
if [ -z "$bad" ]; then rc=0; else rc=1; fi
report 7 "$(verdict $rc)" "OFF flags in configure line, nm -D lm::/flashlight symbols=$syms, LICENSE and THIRD_PARTY_NOTICES.md present, tracked model files=$models${bad:+ ($bad )}"

# 8: plain cargo test without the model variables, plus the statements above having just passed
env -u SH_MODEL -u SH_EMBED_MODEL -u SH_AMI_DIR -u SH_REF_DIR -u SH_OFFLINE_REF_DIR -u SH_IDENT_NPZ -u SH_REF_PYTHON cargo test --release >"$LOG/plain.log" 2>&1; rc=$?
report 8 "$(verdict $rc)" "plain cargo test without model: $(grep -c '^test .* ok$' "$LOG/plain.log") tests passed; statements 1 to 5 above"

# 9: voiceprints against the bake-off's vectors
mkdir -p target/ref
if "$SH_REF_PYTHON" scripts/export_reference.py "$SH_IDENT_NPZ" target/ref/ident.json >"$LOG/export.log" 2>&1; then
  run_tests vp --test voiceprint_parity; rc=$?
else
  cat "$LOG/export.log" >&2; rc=1
fi
sum=$(grep -o 'VOICEPRINT_SUMMARY.*' "$LOG/vp.log" | head -1)
report 9 "$(verdict $rc)" "voiceprints over 16 meetings, cosine limit 0.999: ${sum:-no summary}"

# 10: nothing before the switch, the switch, the control cases
run_tests switch --test switch; rc=$?
report 10 "$(verdict $rc)" "switch tests: $(grep -o 'SWITCH ok.*' "$LOG/switch.log" | head -1); $(grep -c 'SWITCH slot' "$LOG/switch.log") slots checked; ONNX Runtime absent from the process maps until the switch"

# 11: the embed command
run_tests embedcmd --test embed_cmd; rc=$?
report 11 "$(verdict $rc)" "embed command: $(grep -o 'EMBED_CMD .*' "$LOG/embedcmd.log" | tr '\n' ';')"

# 12: batch
run_tests batch --test batch_parity; rc=$?
report 12 "$(verdict $rc)" "batch: $(grep -o 'BATCH_SUMMARY.*' "$LOG/batch.log" | head -1); $(grep -o 'BATCH_CPU.*' "$LOG/batch.log" | head -1)"

# 13: no C++ symbol defined by both runtimes
LIB=target/release/lib
cxx_syms() { for f in "$@"; do nm -D --defined-only --demangle "$f" 2>/dev/null; done | cut -d' ' -f3- | grep -F '::' | sort -u; }
cxx_syms "$LIB/libonnxruntime.so" "$LIB/libsherpa-onnx-c-api.so" >"$LOG/onnx.syms"
others=$(for f in "$LIB"/*.so*; do [ -L "$f" ] && continue; case "$f" in */libonnxruntime.so|*/libsherpa-onnx-c-api.so) ;; *) echo "$f" ;; esac; done)
# shellcheck disable=SC2086
cxx_syms $others >"$LOG/nemo.syms"
both=$(comm -12 "$LOG/onnx.syms" "$LOG/nemo.syms" | wc -l)
onnx_all=$(for f in "$LIB/libonnxruntime.so" "$LIB/libsherpa-onnx-c-api.so"; do nm -D --defined-only "$f"; done | grep -c " [TWVuBDR] ")
if [ "$both" -eq 0 ] && [ -s "$LOG/nemo.syms" ] && grep -q 'runs_with_both_runtimes=16' "$LOG/vp.log"; then rc=0; else rc=1; fi
report 13 "$(verdict $rc)" "C++ symbols defined: onnxruntime+sherpa-onnx=$(wc -l <"$LOG/onnx.syms") (of $onnx_all exported symbols, all C) nemo+ggml=$(wc -l <"$LOG/nemo.syms") defined in both=$both; $(grep -o 'runs_with_both_runtimes=[0-9]*' "$LOG/vp.log" | head -1) of 16 runs"

# 14: bad voiceprint input
cargo test --release --test errors -- embed voiceprint embeddings_without --test-threads=1 >"$LOG/err14.log" 2>&1; rc=$?
report 14 "$(verdict $rc)" "voiceprint error cases: $(grep -c '^test .* ok$' "$LOG/err14.log") passed (usage 2, embed_model_unavailable 4, bad turns file 2)"

# 15: pinned archive, no download in the build
PIN=7e8dcc277dfab8efdb4a3461df46983fa565a95313732ecb4ae1682f0b3ff58d
ARCHIVE="${SH_DEPS_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/speaker-helper}/sherpa-onnx-v2.0.3-linux-x64-shared-no-tts-lib.tar.bz2"
have=$(sha256sum "$ARCHIVE" 2>/dev/null | cut -d' ' -f1)
dl=$(grep -c -i -E 'curl|wget|reqwest|https?://' build.rs)
bad=""
[ "$have" = "$PIN" ] || bad="$bad sha256:${have:-missing}"
[ "$dl" -eq 0 ] || bad="$bad build.rs-download-words:$dl"
grep -q "$PIN" scripts/fetch-deps.sh || bad="$bad pin-missing-in-fetch-deps"
grep -q 'sherpa-onnx' THIRD_PARTY_NOTICES.md && grep -q 'ONNX Runtime' THIRD_PARTY_NOTICES.md && grep -q 'TitaNet' THIRD_PARTY_NOTICES.md || bad="$bad notices"
if [ -z "$bad" ]; then rc=0; else rc=1; fi
report 15 "$(verdict $rc)" "archive sha256 ${have:-missing} equals the pin; build.rs download words=$dl; notices cover sherpa-onnx, ONNX Runtime, TitaNet${bad:+ ($bad )}"

# 19: final arrives within 2 s of stdin close with the reference pool vectors
run_tests latency --test final_latency; rc=$?
report 19 "$(verdict $rc)" "final latency at 20x real time (limit 2.0 s): $(grep -o 'FINAL_LATENCY.*' "$LOG/latency.log" | tr '\n' ';')"

echo "logs: $LOG"
[ "$FAILS" -eq 0 ]
