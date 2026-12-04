# Protocol 1

speaker-helper speaks a small binary-in, JSON-lines-out protocol over its standard streams. This page describes protocol version 1: the streaming preset, voiceprints, the offline (batch) preset and the `embed` command.

## Audio in (stdin)

One format everywhere: 32-bit float, little-endian, 16 kHz, mono. Audio arrives as frames:

```
u32 little-endian sample count N, then N f32 little-endian samples
```

- N is at most 160,000 (10 seconds). N = 0 or N above 160,000 is a protocol error.
- A frame may be shorter than 10 seconds. A host that sends 10 s frames gets one answer per frame.
- End of input (stdin closes) means the session is over. EOF in the middle of a frame is a protocol error.
- Control frame: sample count `0xFFFFFFFF`, then a u32 little-endian byte length (at most 4,096) and that many bytes of JSON holding exactly one key, `embeddings` (boolean). It switches voiceprints on or off in a running session (see Voiceprints). Without `--embed-model` the helper answers with one `step` line (no turns) that also carries `"embeddings":false` and `"warning":"voiceprint_model_not_installed"`, and the session goes on. Bad JSON, another key or a bigger length is a protocol error.

## Lines out (stdout)

Every line is one JSON object with a `type`. Times are seconds, rounded to three decimals, counted from the first sample the helper received (counted in samples, never wall time). stdout is flushed after every line.

`hello`, always first:

```
{"type":"hello","protocol":1,"preset":"streaming","device":"gpu:<description>","device_id":"0000:01:00.0","load_secs":2.1,"vram_mib":959,"rss_mib":330,"embeddings":false}
```

`device` is `cpu` or `gpu:` plus the card's description (`#k` is appended when the host asked for the k-th of several identical cards). `device_id` is the PCI bus id and is left out when the driver does not report one. `vram_mib` is the GPU memory the model took, `rss_mib` the process resident size.

`step`, exactly one per audio frame, in order:

```
{"type":"step","received_secs":61.36,"turns":[{"slot":0,"start":58.10,"end":60.42}]}
```

`received_secs` is the total audio received so far. A step carries only speech finalised by that frame, and never repeats or revises anything sent before. `turns` may be empty. A speaker still talking at the end of a frame is sent as a piece ending at the finalised point and the next pieces continue it with the same slot, so one long turn can arrive as several adjacent pieces; a host that wants whole turns joins pieces of one slot whose end equals the next one's start. Within a line, pieces are sorted by start then slot.

`final`, once, when input ends or the lease runs out, then the helper exits 0. It has the same fields as a step and carries only the last pieces, not a recap. A final piece can end up to one model frame (80 ms) after `received_secs`, because the model labels the padded last frame.

`error`, the last line before any non-zero exit:

```
{"type":"error","code":"protocol","message":"frame sample count 0 is not allowed"}
```

## Voiceprints

`--embed-model PATH` names the voiceprint model (TitaNet-large, ONNX). `--embeddings true` needs it (exit 2, `usage`, without it) and loads it before `hello`; `hello` then says `"embeddings":true`. A path that does not exist exits 4 with `embed_model_unavailable` at start, even with embeddings off; a file that cannot be loaded does too, when `--embeddings true` loads it before `hello`. A load failure at a later switch is a warning, not an exit (see below). With `--embeddings false` the model is not loaded and ONNX Runtime is not mapped into the process; no line carries `voiceprints`.

A voiceprint is computed from a slot's single-talker speech: frames where only that slot is active (same hysteresis as the turns), each run shortened by 0.1 s at both ends, runs under 0.3 s dropped. The helper keeps up to 60 s of it per slot (and, for the final vector, the longest runs up to 60 s) in memory whenever `--embed-model` is given, even with embeddings off, so a later switch can give vectors for what was already heard. Nothing is written to disk.

When a slot's single-talker audio first reaches 5, 10, 20, 30 and 60 s, a vector of exactly that first stretch is computed on a thread of its own and goes out in a following `step` line:

```
{"type":"step","received_secs":120.0,"turns":[],"voiceprints":{"0":{"speech_secs":5.0,"vector":[... 192 floats ...]}}}
```

The key is the slot as a string; `speech_secs` is the audio the vector used; the vector is L2-normalised, floats printed to round-trip. A step line carries at most one vector per slot: when several are ready (a long single-talker run crosses several lengths at once), the rest wait for the following lines, in order of length. `final` carries one vector per slot made from up to 60 s of its longest single-talker runs (every slot that has any such audio), and drops checkpoints still waiting. The helper recomputes a slot's pool vector in the background whenever its pool changed (at most once per 30 s of received audio per slot), so `final` only recomputes the slots changed since their last vector, on up to 4 extractors in parallel, and arrives within 2 s of stdin closing when frames come at up to 20 times real time. A vector is never sent in a step before the audio it uses has been received.

Switch, with `--embed-model` given: `{"embeddings":true}` loads the model if needed, answers one `step` line with `"turns":[]` and `"embeddings":true`, then computes for each slot the vector of the largest length it has already reached; later lengths follow as usual. `{"embeddings":false}` answers with `"embeddings":false` and stops new vectors; vectors in flight are dropped. If the model cannot be loaded at the switch, the run does not end: the helper answers one `step` line with `"turns":[]`, `"embeddings":false` and `"warning":"voiceprint_model_unavailable"` (the load error goes to stderr only), keeps running with embeddings off, and a later `{"embeddings":true}` tries the load again. The turns are the same with or without the switch.

## Offline (batch) preset

`--preset offline` reads raw f32le 16 kHz mono samples (no frame headers) from stdin until EOF, or from `--input PATH`, and prints `hello` (`"preset":"offline"`) then one `result` line, and exits 0:

```
{"type":"result","duration":2222.3,"speakers":4,"turns":[{"slot":0,"start":3.74,"end":6.85}]}
```

`turns` are whole turns (adjacent pieces of a slot joined), sorted by start then slot; `speakers` counts the slots with a turn. With `--embeddings true` the line also carries `voiceprints`, one pool vector per slot as in `final`. `--device cpu` is allowed (and `auto` falls back to the CPU when there is no discrete GPU); on a GPU admission needs 600 MiB plus `--reserve-mib` plus 512 MiB. The lease does not apply.

## The `embed` command

```
speaker-helper embed --protocol 1 --embed-model PATH --turns FILE [--input AUDIO]
```

Audio is raw f32le 16 kHz mono on stdin, or `--input`. `FILE` is a JSON list of `{"slot":0,"start":1.5,"end":4.2}` (seconds). Single-talker speech is derived with the same rules as above (a 10 ms frame mask per slot, exclusive runs, trims). Output: a `hello` line (`"preset":"embed"`, `"device":"cpu"`) and one `result` line with `voiceprints` keyed by slot, each from up to 60 s of that slot's longest single-talker runs. A slot with no single-talker audio is absent. A turns file that is not a list of `{slot,start,end}` exits 2 (`usage`); a missing or unloadable model exits 4 (`embed_model_unavailable`).

## Slots and thresholds

A slot is the model's 0-based speaker index (up to the model's capacity). Turns come from per-slot hysteresis at 0.5 on the model's frame probabilities: a piece opens at the first frame above 0.5 and closes at the first later frame below 0.5; the closing frame cannot reopen.

## Exit codes and error codes

| Exit | Code | When |
|---|---|---|
| 0 | | `final` printed |
| 1 | `runtime` | the library failed mid-stream (message holds its error) |
| 2 | `usage` | unknown flag, missing or bad value, `--embeddings true` without `--embed-model`, a bad `--turns` file |
| 2 | `version_mismatch` | `--protocol` is not 1 |
| 2 | `protocol` | bad frame: zero or oversized count, input cut short, bad control frame |
| 2 | `device_not_found` | `--device` matches nothing (the message lists the descriptions) |
| 2 | `not_supported` | streaming on CPU |
| 3 | `no_capacity` | free GPU memory is below 959 MiB (600 MiB offline) + `--reserve-mib` + 512 MiB |
| 4 | `model_unavailable` | the diarization model file is missing or cannot be loaded |
| 4 | `embed_model_unavailable` | at start: the voiceprint model file is missing, or `--embeddings true` cannot load it (also the `embed` command) |

## Device selection

`--device auto` picks the first discrete GPU of the Vulkan backend and skips integrated ones. `pci:<id>` matches the PCI bus id ggml reports. Anything else is matched against the GPU's description, exactly (surrounding spaces trimmed, case-sensitive); with several identical cards the first in ggml's order is used and `NAME#k` (k from 1) picks the k-th. `cpu` selects the CPU, which streaming refuses and the offline preset accepts. Admission reads the chosen device's free memory before loading and refuses unless it holds the model's need plus the reserve plus 512 MiB. It is a read, not a reservation.

## Lifetime

The helper exits when stdin closes. With `--lease-secs N` (N above 0) it also finishes after N seconds without a frame: `final`, exit 0. On Linux it sets `PR_SET_PDEATHSIG` so it dies with its parent, and runs at nice 19 with `SCHED_BATCH`.
