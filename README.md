# speaker-helper

A small program that tells you who is speaking when, live. It runs NVIDIA's Nemotron 3 Diarization (Sortformer) model through [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) on the GPU (Vulkan), reads 16 kHz audio on standard input and prints one JSON line per audio frame on standard output. On request it also computes speaker voiceprints (TitaNet-large through sherpa-onnx, on the CPU), runs offline over a whole recording, and embeds the speakers of turns you already have.

It opens no socket, reads no config file and stores nothing. A host application starts it as a child process, writes audio to its stdin and reads turns from its stdout. When the host goes away the helper goes away.

## What it prints

Speaker turns as pieces: each `step` line carries the speech finalised by that frame, labelled with a speaker slot (the model's 0-based speaker index), in seconds from the first sample received. A speaker who is still talking is cut at the finalised point and continues in the next line with the same slot, so a host that wants whole turns joins adjacent pieces of one slot. The full format is in [docs/protocol.md](docs/protocol.md).

```
{"type":"hello","protocol":1,"preset":"streaming","device":"gpu:<card name>","device_id":"0000:01:00.0","load_secs":2.1,"vram_mib":959,"rss_mib":330,"embeddings":false}
{"type":"step","received_secs":10.0,"turns":[{"slot":0,"start":3.74,"end":6.85}]}
{"type":"final","received_secs":2222.3,"turns":[]}
```

## Build

Requirements: Rust, curl, CMake, Ninja, a C++ compiler, the Vulkan SDK (headers, loader and `glslc`), and a Linux x86_64 machine with a Vulkan GPU. The NeMo-Speech.cpp submodule and its `llama.cpp` submodule must be checked out; the other submodules are not needed.

```
git submodule update --init third_party/NeMo-Speech.cpp
git -C third_party/NeMo-Speech.cpp submodule update --init llama.cpp
scripts/fetch-deps.sh
cargo build --release
```

NeMo-Speech.cpp links a static SentencePiece that it looks for under its `.deps/` directory (`scripts/build_sentencepiece_static.sh` in the submodule builds it). The build compiles the library with CMake into `target/nemo-build/`, with the Vulkan backend on and everything the helper does not use off (flashlight and KenLM, text to speech, CLI, microphone capture, HTTP and gRPC servers, translation, speech LLM, full duplex, text normalization). The shared libraries are copied to `target/<profile>/lib/` and the binary finds them through an `$ORIGIN/lib` rpath, so ship `lib/` next to the binary. The exact configure command is written to `target/nemo-build/configure-command.txt`.

### Windows (cross build from Linux)

`scripts/build-windows.sh` builds `target/x86_64-pc-windows-msvc/release/speaker-helper.exe` with cargo-xwin (clang-cl, lld-link, static CRT), the pinned Vulkan-Headers and the sherpa-onnx `win-x64-shared-MT-Release-no-tts` archive (both fetched by `scripts/fetch-deps.sh windows`). NeMo-Speech.cpp and ggml are linked into the exe, so beside it sit only `onnxruntime.dll`, `onnxruntime_providers_shared.dll` and `sherpa-onnx-c-api.dll`, loaded the first time voiceprints are needed. `vulkan-1.dll` is delay loaded: without a Vulkan driver the helper still starts and runs on the CPU. On Windows the helper is for speakers and names after a meeting: `--preset offline` (CPU or GPU) and `embed`; `--preset streaming` on the CPU is refused as everywhere. `scripts/check-windows.sh` runs the proof on a Windows machine over ssh (`SH_WIN_HOST`).

Voiceprints, the offline preset and the `embed` command are described in [docs/protocol.md](docs/protocol.md):

```
speaker-helper --protocol 1 --diar-model D.gguf --embed-model T.onnx --embeddings true < frames.bin
speaker-helper --protocol 1 --diar-model D.gguf --preset offline --input audio.f32
speaker-helper embed --protocol 1 --embed-model T.onnx --turns turns.json --input audio.f32
```

## Dependencies

The voiceprint step uses the sherpa-onnx v2.0.3 shared libraries (they carry ONNX Runtime 1.28.2). `scripts/fetch-deps.sh` is the only thing that downloads: it fetches the archive by URL into `${SH_DEPS_DIR:-$XDG_CACHE_HOME/speaker-helper}` (default `~/.cache/speaker-helper`), checks its pinned SHA-256 and extracts it. The build never downloads; it copies the libraries from that cache and stops with a message when they are missing. Run `scripts/fetch-deps.sh` once before `cargo build`. The helper loads the sherpa-onnx library with `dlopen` the first time voiceprints are needed, so a run without voiceprints never maps ONNX Runtime.

## Model

Download the model files yourself; the helper downloads nothing and the repository holds neither. The diarization file used in testing is `Nemotron-3-Diarization.q8_0.gguf` from the Nemotron 3 Diarization repository on Hugging Face; keep NVIDIA's model agreement and notices with any copy. The voiceprint model is TitaNet-large (English, 192 dimensions) as an ONNX file, NVIDIA's weights under CC-BY-4.0; keep the attribution in THIRD_PARTY_NOTICES.md with any copy.

## Run

```
speaker-helper --protocol 1 --diar-model Nemotron-3-Diarization.q8_0.gguf \
  --preset streaming --device auto --lease-secs 30 < frames.bin
```

| Flag | Meaning |
|---|---|
| `--protocol 1` | Required. A different number exits 2 with `version_mismatch`. |
| `--diar-model PATH` | Required. The GGUF model. |
| `--preset streaming\|offline` | `streaming` (default) is live; `offline` reads raw f32le audio until EOF (or `--input PATH`) and prints one `result` line. |
| `--device D` | `auto` (default: the first discrete GPU, integrated ones skipped), `pci:<bus id>`, an exact GPU description, `NAME#k` for the k-th of several identical cards, or `cpu` (refused for streaming, allowed offline). |
| `--reserve-mib N` | Memory to leave free for the host's own models (default 0). |
| `--lease-secs N` | Seconds without a frame before the helper finishes on its own (default 30, 0 turns it off). |
| `--embed-model PATH` | The TitaNet-large ONNX file. A missing path exits 4 (`embed_model_unavailable`). Needed to switch voiceprints on mid-run. |
| `--embeddings true\|false` | Voiceprints from the start (default false; `true` needs `--embed-model`, else exit 2). |
| `--input PATH` | Offline preset only: raw f32le audio file instead of stdin. |

Exit codes: 0 done, 1 runtime failure, 2 usage or protocol error, 3 not enough free GPU memory, 4 a model missing or not loadable. Every failure prints one `error` line on stdout first. stderr carries diagnostics only.

On Linux the helper sets `PR_SET_PDEATHSIG` (it is killed with its parent), nice 19 and `SCHED_BATCH`.

## Test

```
cargo test --release            # no model needed: protocol, matcher and error tests
SH_MODEL=... SH_EMBED_MODEL=... SH_AMI_DIR=... SH_REF_DIR=... SH_OFFLINE_REF_DIR=... \
  SH_IDENT_NPZ=... SH_REF_PYTHON=... scripts/check.sh
```

`scripts/check.sh` builds, runs every test with the model and prints PASS or FAIL for each done statement with the measured value. `SH_MODEL` is the GGUF file, `SH_AMI_DIR` a folder of 16 kHz mono PCM16 WAV meetings, `SH_REF_DIR` and `SH_OFFLINE_REF_DIR` folders of reference RTTM files (one `<meeting>.rttm` per WAV, made by thresholding the model's frame probabilities at 0.5 per speaker, from a streaming and an offline run), `SH_EMBED_MODEL` the TitaNet ONNX file, `SH_IDENT_NPZ` the reference voiceprints (arrays `emb` and `meta`) that `scripts/export_reference.py` converts to JSON with the numpy of `SH_REF_PYTHON`.

## Licence

MIT, see [LICENSE](LICENSE). Third-party code and its notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). NeMo-Speech.cpp and sherpa-onnx are Apache-2.0, ONNX Runtime is MIT.
