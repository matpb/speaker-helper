#!/usr/bin/env bash
# Proves done statements 1 to 8. Needs SH_MODEL, SH_AMI_DIR and SH_REF_DIR; exits non-zero on any FAIL.
set -u
cd "$(dirname "$0")/.."
for v in SH_MODEL SH_AMI_DIR SH_REF_DIR; do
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
env -u SH_MODEL -u SH_AMI_DIR -u SH_REF_DIR cargo test --release >"$LOG/plain.log" 2>&1; rc=$?
report 8 "$(verdict $rc)" "plain cargo test without model: $(grep -c '^test .* ok$' "$LOG/plain.log") tests passed; statements 1 to 5 above"

echo "logs: $LOG"
[ "$FAILS" -eq 0 ]
