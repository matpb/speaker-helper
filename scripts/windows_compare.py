#!/usr/bin/env python3
"""Comparisons for scripts/check-windows.sh, standard library only.

  windows_compare.py turns RESULT_JSONL REF_RTTM LIMIT_PCT   per-slot share of 10 ms frames labelled differently
  windows_compare.py reftrn REF_RTTM OUT_JSON                RTTM turns as the embed command's turns file
  windows_compare.py vp RESULT_JSONL IDENT_JSON MEETING MIN  cosine of each slot's voiceprint with the reference pool row
"""
import json
import math
import sys


def rttm(path):
    slots = {}
    for line in open(path):
        f = line.split()
        if f and f[0] == "SPEAKER":
            slot = int(f[7].split("_")[-1])
            slots.setdefault(slot, []).append((float(f[3]), float(f[3]) + float(f[4])))
    return slots


def last_result(path):
    for line in reversed(open(path).read().splitlines()):
        if line.strip():
            v = json.loads(line)
            if v.get("type") == "result":
                return v
            break
    sys.exit(f"FAIL no result line in {path}")


def mask(turns, n):
    m = bytearray(n)
    for s, e in turns:
        for f in range(round(s * 100), min(round(e * 100), n)):
            m[f] = 1
    return m


def cmd_turns(result, ref, limit):
    got = {}
    for t in last_result(result)["turns"]:
        got.setdefault(t["slot"], []).append((t["start"], t["end"]))
    want = rttm(ref)
    if sorted(got) != sorted(want):
        sys.exit(f"FAIL slots {sorted(got)} differ from the reference {sorted(want)}")
    worst = 0.0
    parts = []
    for slot in sorted(want):
        n = int(max(e for _, e in want[slot] + got[slot]) * 100) + 2
        a, b = mask(got[slot], n), mask(want[slot], n)
        differ = sum(1 for x, y in zip(a, b) if x != y)
        pct = 100.0 * differ / max(1, sum(b))
        worst = max(worst, pct)
        parts.append(f"slot{slot}={pct:.2f}%")
    print(f"worst_slot_frame_disagreement_pct={worst:.2f} ({' '.join(parts)}) limit={limit}")
    sys.exit(0 if worst < float(limit) else 1)


def cmd_reftrn(ref, out):
    turns = [{"slot": s, "start": a, "end": e} for s, v in sorted(rttm(ref).items()) for a, e in sorted(v)]
    json.dump(turns, open(out, "w"))
    print(f"{len(turns)} turns")


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def cmd_vp(result, ident, meeting, floor):
    vps = last_result(result)["voiceprints"]
    rows = {r["hyp"]: r for r in json.load(open(ident))["rows"] if r["meeting"] == meeting and r["kind"] == "pool"}
    want = sorted(int(h.split("_")[-1]) for h in rows)
    if sorted(int(k) for k in vps) != want:
        sys.exit(f"FAIL voiceprint slots {sorted(vps)} differ from the reference {want}")
    low = 1.0
    parts = []
    for slot, item in sorted(vps.items(), key=lambda kv: int(kv[0])):
        ref = rows[f"speaker_{slot}"]
        if len(item["vector"]) != 192 or abs(item["speech_secs"] - ref["length"]) > 2e-3:
            sys.exit(f"FAIL slot {slot}: {len(item['vector'])} floats, {item['speech_secs']} s against {ref['length']} s")
        c = cosine(item["vector"], ref["vector"])
        low = min(low, c)
        parts.append(f"slot{slot}={c:.6f}")
    print(f"min_cosine={low:.6f} ({' '.join(parts)}) limit={floor}")
    sys.exit(0 if low >= float(floor) else 1)


if __name__ == "__main__":
    cmds = {"turns": (cmd_turns, 3), "reftrn": (cmd_reftrn, 2), "vp": (cmd_vp, 4)}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds or len(sys.argv) - 2 != cmds[sys.argv[1]][1]:
        sys.exit(__doc__)
    cmds[sys.argv[1]][0](*sys.argv[2:])
