#!/usr/bin/env python3
"""Score the three-prompt ablation (Section 5.5): open-ended, target-type hint, strong recovery.

    python scripts/score_ablation.py

Writes results/prompt_ablation/summary.csv with, for every (condition, family, model),
the number of sampled items, complete target recognition, and, for M-THW / M-THP,
the rate at which the response explicitly reports text (detection).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gestalt_scoring import RULES, phrase_detection, word_detection  # noqa: E402
from score import fmt  # noqa: E402

csv.field_size_limit(10**9)
ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["open_ended", "target_type", "strong_recovery"]
DETECTION = {"M-THW": word_detection, "M-THP": phrase_detection}


def main() -> None:
    with (ROOT / "data" / "annotations.jsonl").open(encoding="utf-8") as handle:
        items = {row["item_id"]: row for row in map(json.loads, handle)}
    counts = defaultdict(lambda: [0, 0, 0])  # n, recognized, detected
    with (ROOT / "results" / "prompt_ablation" / "responses.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            item = items[row["item_id"]]
            family = item["family"]
            ok = row["status"] == "ok"
            key = (row["condition"], family, row["model"])
            counts[key][0] += 1
            counts[key][1] += int(ok and RULES[family](item, row["response"]))
            if family in DETECTION:
                counts[key][2] += int(ok and DETECTION[family](row["response"]) == "detected")

    rows = []
    for (condition, family, model), (n, hit, det) in sorted(
            counts.items(), key=lambda kv: (CONDITIONS.index(kv[0][0]), kv[0][1], kv[0][2])):
        rows.append({"condition": condition, "family": family, "model": model, "n": n,
                     "recognition": fmt(100 * hit / n),
                     "detection": fmt(100 * det / n) if family in DETECTION else ""})
    out = ROOT / "results" / "prompt_ablation" / "summary.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "family", "model", "n", "recognition", "detection"])
        writer.writeheader()
        writer.writerows(rows)

    # Headline check for M-THW: detection under directed prompts vs. open-ended, and best recognition
    thw = {(r["condition"], r["model"]): r for r in rows if r["family"] == "M-THW"}
    models = sorted({m for _, m in thw})
    improved = [m for m in models
                if max(float(thw[(c, m)]["detection"]) for c in ("target_type", "strong_recovery"))
                > float(thw[("open_ended", m)]["detection"])]
    best = max(float(r["recognition"]) for r in thw.values() if r["condition"] != "open_ended")
    print(f"M-THW: directed prompts raise detection for {len(improved)}/{len(models)} models; "
          f"max complete recognition under directed prompts = {best:.2f}%")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
