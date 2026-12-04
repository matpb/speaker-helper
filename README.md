# speaker-helper

A small program that tells you who is speaking when, live. It runs NVIDIA's Nemotron 3 Diarization (Sortformer) model through [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) on the GPU (Vulkan), reads 16 kHz audio on standard input and prints one JSON line per audio frame on standard output.

It opens no socket, reads no config file and stores nothing. A host application starts it as a child process, writes audio to its stdin and reads turns from its stdout. When the host goes away the helper goes away.

## What it prints

Speaker turns as pieces: each `step` line carries the speech finalised by that frame, labelled with a speaker slot (the model's 0-based speaker index), in seconds from the first sample received. A speaker who is still talking is cut at the finalised point and continues in the next line with the same slot, so a host that wants whole turns joins adjacent pieces of one slot. The full format is in [docs/protocol.md](docs/protocol.md).

```
{"type":"hello","protocol":1,"preset":"streaming","device":"gpu:<card name>","device_id":"0000:01:00.0","load_secs":2.1,"vram_mib":959,"rss_mib":330,"embeddings":false}
{"type":"step","received_secs":10.0,"turns":[{"slot":0,"start":3.74,"end":6.85}]}
{"type":"final","received_secs":2222.3,"turns":[]}
```

## Build

Requirements: Rust, CMake, Ninja, a C++ compiler, the Vulkan SDK (headers, loader and `glslc`), and a Linux x86_64 machine with a Vulkan GPU. The NeMo-Speech.cpp submodule and its `llama.cpp` submodule must be checked out; the other submodules are not needed.

```
git submodule update --init third_party/NeMo-Speech.cpp
git -C third_party/NeMo-Speech.cpp submodule update --init llama.cpp
cargo build --release
```

NeMo-Speech.cpp links a static SentencePiece that it looks for under its `.deps/` directory (`scripts/build_sentencepiece_static.sh` in the submodule builds it). The build compiles the library with CMake into `target/nemo-build/`, with the Vulkan backend on and everything the helper does not use off (flashlight and KenLM, text to speech, CLI, microphone capture, HTTP and gRPC servers, translation, speech LLM, full duplex, text normalization). The shared libraries are copied to `target/<profile>/lib/` and the binary finds them through an `$ORIGIN/lib` rpath, so ship `lib/` next to the binary. The exact configure command is written to `target/nemo-build/configure-command.txt`.

## Model

Download the GGUF yourself; the helper downloads nothing and the repository does not hold it. The file used in testing is `Nemotron-3-Diarization.q8_0.gguf` from the Nemotron 3 Diarization repository on Hugging Face. Keep NVIDIA's model agreement and notices with any copy of the weights.

## Run

```
speaker-helper --protocol 1 --diar-model Nemotron-3-Diarization.q8_0.gguf \
  --preset streaming --device auto --lease-secs 30 < frames.bin
```

| Flag | Meaning |
|---|---|
| `--protocol 1` | Required. A different number exits 2 with `version_mismatch`. |
| `--diar-model PATH` | Required. The GGUF model. |
| `--preset streaming` | The only preset in this milestone. `offline` exits 2 with `not_supported`. |
| `--device D` | `auto` (default: the first discrete GPU, integrated ones skipped), `pci:<bus id>`, an exact GPU description, `NAME#k` for the k-th of several identical cards, or `cpu` (refused for streaming). |
| `--reserve-mib N` | Memory to leave free for the host's own models (default 0). |
| `--lease-secs N` | Seconds without a frame before the helper finishes on its own (default 30, 0 turns it off). |
| `--embeddings`, `--embed-model` | Voiceprints are not in this milestone; asking for them exits 2 with `not_supported`. |

Exit codes: 0 done, 1 runtime failure, 2 usage or protocol error, 3 not enough free GPU memory, 4 model missing or not loadable. Every failure prints one `error` line on stdout first. stderr carries diagnostics only.

On Linux the helper sets `PR_SET_PDEATHSIG` (it is killed with its parent), nice 19 and `SCHED_BATCH`.

## Test

```
cargo test --release            # no model needed: protocol, matcher and error tests
SH_MODEL=... SH_AMI_DIR=... SH_REF_DIR=... scripts/check.sh
```

`scripts/check.sh` builds, runs every test with the model and prints PASS or FAIL for each done statement with the measured value. `SH_MODEL` is the GGUF file, `SH_AMI_DIR` a folder of 16 kHz mono PCM16 WAV meetings, `SH_REF_DIR` the folder of reference RTTM files the parity test compares against (one `<meeting>.rttm` per WAV, made by thresholding the model's frame probabilities at 0.5 per speaker).

## Licence

MIT, see [LICENSE](LICENSE). Third-party code and its notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). NeMo-Speech.cpp is Apache-2.0.
