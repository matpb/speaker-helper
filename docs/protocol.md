# Protocol 1

speaker-helper speaks a small binary-in, JSON-lines-out protocol over its standard streams. This page describes protocol version 1, streaming preset.

## Audio in (stdin)

One format everywhere: 32-bit float, little-endian, 16 kHz, mono. Audio arrives as frames:

```
u32 little-endian sample count N, then N f32 little-endian samples
```

- N is at most 160,000 (10 seconds). N = 0 or N above 160,000 is a protocol error.
- A frame may be shorter than 10 seconds. A host that sends 10 s frames gets one answer per frame.
- End of input (stdin closes) means the session is over. EOF in the middle of a frame is a protocol error.
- Control frame: sample count `0xFFFFFFFF`, then a u32 little-endian byte length (at most 4,096) and that many bytes of JSON holding exactly one key, `embeddings` (boolean). In this build the helper has no voiceprint model, so it answers with one `step` line (no turns) that also carries `"embeddings":false` and `"warning":"voiceprint_model_not_installed"`, and the session goes on. Bad JSON, another key or a bigger length is a protocol error.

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

## Slots and thresholds

A slot is the model's 0-based speaker index (up to the model's capacity). Turns come from per-slot hysteresis at 0.5 on the model's frame probabilities: a piece opens at the first frame above 0.5 and closes at the first later frame below 0.5; the closing frame cannot reopen.

## Exit codes and error codes

| Exit | Code | When |
|---|---|---|
| 0 | | `final` printed |
| 1 | `runtime` | the library failed mid-stream (message holds its error) |
| 2 | `usage` | unknown flag, missing or bad value |
| 2 | `version_mismatch` | `--protocol` is not 1 |
| 2 | `protocol` | bad frame: zero or oversized count, input cut short, bad control frame |
| 2 | `device_not_found` | `--device` matches nothing (the message lists the descriptions) |
| 2 | `not_supported` | offline preset, voiceprints, or streaming on CPU |
| 3 | `no_capacity` | free GPU memory is below 959 MiB + `--reserve-mib` + 512 MiB |
| 4 | `model_unavailable` | the model file is missing or cannot be loaded |

## Device selection

`--device auto` picks the first discrete GPU of the Vulkan backend and skips integrated ones. `pci:<id>` matches the PCI bus id ggml reports. Anything else is matched against the GPU's description, exactly (surrounding spaces trimmed, case-sensitive); with several identical cards the first in ggml's order is used and `NAME#k` (k from 1) picks the k-th. `cpu` selects the CPU, which streaming refuses. Admission reads the chosen device's free memory before loading and refuses unless it holds the model's need plus the reserve plus 512 MiB. It is a read, not a reservation.

## Lifetime

The helper exits when stdin closes. With `--lease-secs N` (N above 0) it also finishes after N seconds without a frame: `final`, exit 0. On Linux it sets `PR_SET_PDEATHSIG` so it dies with its parent, and runs at nice 19 with `SCHED_BATCH`.
