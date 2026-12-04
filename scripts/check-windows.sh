#!/usr/bin/env bash
# Statements 21 and 22 on a GPU-less Windows x64 host over ssh (SH_WIN_HOST); env as scripts/check.sh, see README.
# CPU numerics differ from the Vulkan reference: turns within 2 % of frames per slot, voiceprint cosine 0.999.
set -u
cd "$(dirname "$0")/.."
for v in SH_WIN_HOST SH_MODEL SH_EMBED_MODEL SH_AMI_DIR SH_REF_DIR SH_OFFLINE_REF_DIR SH_IDENT_NPZ SH_REF_PYTHON; do
  if [ -z "${!v:-}" ]; then echo "check-windows.sh: $v is not set" >&2; exit 2; fi
done
TARGET=x86_64-pc-windows-msvc
OUT="target/$TARGET/release"
DIR="${SH_WIN_DIR:-speaker-helper-test}"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "$SH_WIN_HOST")
WORK=$(mktemp -d)
DATA=target/windows-data
mkdir -p "$DATA" target/ref
MODEL_NAME=$(basename "$SH_MODEL")
EMBED_NAME=$(basename "$SH_EMBED_MODEL")
FAILS=0
F22=0
report() {
  printf '%s. %s  %s\n' "$1" "$2" "$3"
  [ "$2" = PASS ] && return
  FAILS=$((FAILS + 1))
  case "$1" in 22?) F22=$((F22 + 1)) ;; esac
}
verdict() { [ "$1" -eq 0 ] && echo PASS || echo FAIL; }
remote() { "${SSH[@]}" "cd $DIR && $*"; }
cmp_py() { python3 -I scripts/windows_compare.py "$@"; }

[ -f "$OUT/speaker-helper.exe" ] || { echo "check-windows.sh: $OUT/speaker-helper.exe is missing, run scripts/build-windows.sh" >&2; exit 2; }
"${SSH[@]}" "echo ok" >/dev/null 2>&1 || { echo "check-windows.sh: cannot reach $SH_WIN_HOST over ssh" >&2; exit 2; }
HOME_WIN=$("${SSH[@]}" "echo %USERPROFILE%" | tr -d '\r' | sed 's/ *$//')

# ---- copy the build and the data ----
"${SSH[@]}" "if not exist $DIR mkdir $DIR" >/dev/null
"${SSH[@]}" "cd $DIR && del /q *.dll speaker-helper.exe 2>nul" >/dev/null
mapfile -t DLLS < "$OUT/shipped-dlls.txt"
tar -C "$OUT" -cf - speaker-helper.exe "${DLLS[@]}" | "${SSH[@]}" "cd $DIR && tar -xf -"
send() { # local file, remote name: copies only when the size differs
  local want have
  want=$(stat -c %s "$1")
  have=$("${SSH[@]}" "for %f in ($DIR\\$2) do @echo %~zf" 2>/dev/null | tr -d '\r ' | head -1)
  [ "$have" = "$want" ] || scp -q "$1" "$SH_WIN_HOST:$DIR/$2"
}
if [ ! -s "$DATA/ES2004a.f32" ]; then
  python3 -I - "$SH_AMI_DIR/ES2004a.wav" "$DATA/ES2004a.f32" <<'EOF'
import array, sys, wave
w = wave.open(sys.argv[1])
assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2), "mono 16 kHz PCM16 expected"
a = array.array("h"); a.frombytes(w.readframes(w.getnframes()))
open(sys.argv[2], "wb").write(array.array("f", (x / 32768.0 for x in a)).tobytes())
EOF
fi
head -c $((16000 * 4 * 60)) "$DATA/ES2004a.f32" > "$DATA/ES2004a_60s.f32"
cmp_py reftrn "$SH_REF_DIR/ES2004a.rttm" "$DATA/ref-turns.json" >/dev/null
echo '[]' > "$DATA/empty-turns.json"
send "$SH_MODEL" "$MODEL_NAME"; send "$SH_EMBED_MODEL" "$EMBED_NAME"
send "$DATA/ES2004a.f32" ES2004a.f32; send "$DATA/ES2004a_60s.f32" ES2004a_60s.f32
send "$DATA/ref-turns.json" ref-turns.json; send "$DATA/empty-turns.json" empty-turns.json
send scripts/windows-remote.ps1 windows-remote.ps1
IDENT="${SH_IDENT_JSON:-target/ref/ident.json}"
[ -f "$IDENT" ] || "$SH_REF_PYTHON" scripts/export_reference.py "$SH_IDENT_NPZ" "$IDENT" >/dev/null

# ---- 22a: the exe starts (a missing DLL would end it with 0xC0000135 before any line) ----
remote "speaker-helper.exe --protocol 1 --diar-model nosuch.gguf --preset offline --device cpu" >"$WORK/start.out" 2>"$WORK/start.err"; rc=$?
if [ $rc -eq 4 ] && grep -q '"code":"model_unavailable"' "$WORK/start.out"; then s=PASS; else s=FAIL; fi
report "22a" $s "exe starts and answers a missing model with exit $rc and its error line"

# ---- 22b: batch on CPU against the Linux offline reference ----
t0=$(date +%s.%N)
remote "speaker-helper.exe --protocol 1 --diar-model $MODEL_NAME --preset offline --device cpu --input ES2004a.f32" >"$WORK/batch.jsonl" 2>"$WORK/batch.err"; rc=$?
wall=$(echo "$(date +%s.%N) - $t0" | bc)
if [ $rc -eq 0 ] && out=$(cmp_py turns "$WORK/batch.jsonl" "$SH_OFFLINE_REF_DIR/ES2004a.rttm" 2); then s=PASS; else s=FAIL; out="exit $rc $(tail -c 300 "$WORK/batch.err")"; fi
hello=$(head -1 "$WORK/batch.jsonl" | grep -o '"device":"[a-z]*"')
report "22b" $s "--device cpu --preset offline on ES2004a, exit $rc, $hello, wall ${wall%.*} s: $out"

# ---- 22c: embed on the reference turns against the Linux voiceprints ----
remote "speaker-helper.exe embed --protocol 1 --embed-model $EMBED_NAME --turns ref-turns.json --input ES2004a.f32" >"$WORK/embed.jsonl" 2>"$WORK/embed.err"; rc=$?
if [ $rc -eq 0 ] && out=$(cmp_py vp "$WORK/embed.jsonl" "$IDENT" ES2004a 0.999); then s=PASS; else s=FAIL; out="exit $rc $(tail -c 300 "$WORK/embed.err")"; fi
report "22c" $s "embed on the reference turns of ES2004a, exit $rc: $out"

# ---- 22d: streaming on the CPU is refused ----
remote "speaker-helper.exe --protocol 1 --diar-model $MODEL_NAME --preset streaming --device cpu --lease-secs 0" >"$WORK/stream.out" 2>/dev/null; rc=$?
if [ $rc -eq 2 ] && grep -q '"code":"not_supported"' "$WORK/stream.out"; then s=PASS; else s=FAIL; fi
report "22d" $s "--preset streaming --device cpu exits $rc: $(head -c 120 "$WORK/stream.out" | tr -d '\r\n')"

# ---- 22e: --device auto with no GPU ----
remote "speaker-helper.exe --protocol 1 --diar-model $MODEL_NAME --preset streaming --device auto --lease-secs 0" >"$WORK/auto-stream.out" 2>/dev/null; rc1=$?
remote "speaker-helper.exe --protocol 1 --diar-model $MODEL_NAME --preset offline --device auto --input ES2004a_60s.f32" >"$WORK/auto-batch.out" 2>/dev/null; rc2=$?
remote "speaker-helper.exe --protocol 1 --diar-model $MODEL_NAME --preset streaming --device \"No Such GPU\" --lease-secs 0" >"$WORK/nodev.out" 2>/dev/null; rc3=$?
remote "speaker-helper.exe --protocol 1 --diar-model $MODEL_NAME --preset offline --device pci:ffff:ff:ff.f --input ES2004a_60s.f32" >"$WORK/nopci.out" 2>/dev/null; rc4=$?
if [ $rc1 -eq 2 ] && grep -q '"code":"not_supported"' "$WORK/auto-stream.out" \
   && [ $rc2 -eq 0 ] && head -1 "$WORK/auto-batch.out" | grep -q '"device":"cpu"' && grep -q '"type":"result"' "$WORK/auto-batch.out" \
   && [ $rc3 -eq 2 ] && grep -q '"code":"device_not_found"' "$WORK/nodev.out" \
   && [ $rc4 -eq 2 ] && grep -q '"code":"device_not_found"' "$WORK/nopci.out"; then s=PASS; else s=FAIL; fi
report "22e" $s "no GPU: streaming auto exits $rc1 not_supported (CPU fallback refused), offline auto exits $rc2 on device cpu, unknown name exits $rc3 and unknown pci id exits $rc4 with device_not_found"

# ---- 22h: no usable Vulkan loader: a broken vulkan-1.dll in the exe's folder stands for a machine without a GPU driver ----
"${SSH[@]}" "cd $DIR && echo not a dll> vulkan-1.dll" >/dev/null
remote "speaker-helper.exe --protocol 1 --diar-model $MODEL_NAME --preset offline --device auto --input ES2004a_60s.f32" >"$WORK/novk.out" 2>"$WORK/novk.err"; rc=$?
"${SSH[@]}" "cd $DIR && del /q vulkan-1.dll" >/dev/null
if [ $rc -eq 0 ] && head -1 "$WORK/novk.out" | grep -q '"device":"cpu"' && grep -q '"type":"result"' "$WORK/novk.out"; then s=PASS; else s=FAIL; fi
report "22h" $s "with an unloadable vulkan-1.dll beside the exe the batch still runs on the CPU, exit $rc"

# ---- 22f and 21: stdin close ends the process; every loaded module is the exe's own or in C:\Windows ----
"${SSH[@]}" "powershell -NoProfile -ExecutionPolicy Bypass -File $DIR\\windows-remote.ps1 -Dir $DIR -Embed $EMBED_NAME" 2>"$WORK/live.err" | tr -d '\r' >"$WORK/live.out"
close_ms=$(sed -n 's/^CLOSE_TO_EXIT_MS \([0-9]*\) exited=True code=0.*/\1/p' "$WORK/live.out")
if [ -n "$close_ms" ] && [ "$close_ms" -lt 2000 ] && grep -q '^HELLO {"type":"hello"' "$WORK/live.out"; then s=PASS; else s=FAIL; fi
report "22f" $s "stdin closed on a running helper: process exited 0 in ${close_ms:-?} ms (limit 2000)"

win_lc=$(echo 'c:\windows\' | tr 'A-Z' 'a-z')
home_lc=$(echo "$HOME_WIN\\$DIR\\" | tr 'A-Z' 'a-z')
outside=$(sed -n 's/^MODULE //p' "$WORK/live.out" | while read -r m; do l=$(echo "$m" | tr 'A-Z' 'a-z'); case "$l" in "$win_lc"*|"$home_lc"*) ;; *) echo "$m" ;; esac; done)
mods=$(sed -n 's/^MODULE //p' "$WORK/live.out" | wc -l)
own=$(sed -n 's/^MODULE //p' "$WORK/live.out" | tr 'A-Z' 'a-z' | grep -c -F "$home_lc")
need_ok=1
for d in "${DLLS[@]}"; do
  if [ "$d" != onnxruntime_providers_shared.dll ] && ! sed -n 's/^MODULE //p' "$WORK/live.out" | tr 'A-Z' 'a-z' | grep -q -F "$home_lc$(echo "$d" | tr 'A-Z' 'a-z')"; then need_ok=0; fi
done
shipped=$(IFS=,; echo "${DLLS[*]}")
if [ -z "$outside" ] && [ "$need_ok" -eq 1 ] && [ "$mods" -gt 0 ]; then s=PASS; else s=FAIL; fi
report 21 $s "scripts/build-windows.sh built the exe (Vulkan on, Metal off, 18.8 flags, static CRT; see its output); shipped DLLs next to it: $shipped; the running helper had $mods modules loaded, $own from its own folder, outside it and C:\\Windows: ${outside:-none}"

# ---- 22g: the bad-input tests, cross built and run on Windows ----
export RUSTFLAGS="-C target-feature=+crt-static"
cargo xwin test --release --target "$TARGET" --test errors --no-run --message-format=json >"$WORK/test-build.json" 2>"$WORK/test-build.log"
TEST_EXE=$(python3 -I -c '
import json, sys
for l in open(sys.argv[1]):
    try: v = json.loads(l)
    except ValueError: continue
    if v.get("reason") == "compiler-artifact" and v.get("target", {}).get("name") == "errors" and v.get("executable"): print(v["executable"])
' "$WORK/test-build.json" | tail -1)
if [ -f "$TEST_EXE" ]; then
  scp -q "$TEST_EXE" "$SH_WIN_HOST:$DIR/errors.exe"
  remote "set SH_BIN=.\\speaker-helper.exe& set SH_MODEL=$MODEL_NAME& set SH_EMBED_MODEL=$EMBED_NAME& errors.exe --nocapture --test-threads=1" >"$WORK/errors.out" 2>&1; rc=$?
  passed=$(sed -n 's/^test result: ok\. \([0-9]*\) passed.*/\1/p' "$WORK/errors.out")
  skipped=$(grep -c 'skipped:' "$WORK/errors.out")
  names=$(grep 'skipped:' "$WORK/errors.out" | grep -o '^test [a-z_]*' | sed 's/^test //' | tr '\n' ' ')
  if [ $rc -eq 0 ] && [ "${passed:-0}" -eq 23 ]; then s=PASS; else s=FAIL; fi
  report "22g" $s "tests/errors.rs cross built and run on Windows: ${passed:-0} of 23 passed (exit $rc); $skipped of them need a GPU and end early with 'skipped': ${names:-none}"
else
  report "22g" FAIL "could not cross build tests/errors.rs: $(tail -3 "$WORK/test-build.log" | tr '\n' ' ')"
fi

# ---- 22 ----
echo "logs: $WORK"
if [ "$F22" -eq 0 ]; then
  report 22 PASS "on the no-GPU machine: starts, batch within 2 % of frames per slot, embed cosine at least 0.999, streaming on cpu refused with exit 2, auto without a GPU answers not_supported or falls back to cpu for batch, stdin close ends the process, bad-input tests pass, no Vulkan loader needed (22a to 22h above)"
else
  report 22 FAIL "$F22 check(s) failed above"
fi
[ "$FAILS" -eq 0 ]
