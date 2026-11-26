#!/usr/bin/env python3
"""Summarize the human reference study (Section 5.5) and the CAPTCHA prototype (Section 6).

    python scripts/score_human_study.py

Uses the per-question-family correctness recorded by the survey server
(human_study/open_family_scores.csv) and the exact-set correctness of each selection
challenge (human_study/captcha_responses.csv). Only respondents with included = 1 count:
human participants who passed both attention checks, and the three VLMs reported in the paper.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import PO_FAMILIES, fmt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "human_study"


def read(name: str) -> list[dict]:
    with (ROOT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    people = {r["respondent"]: r for r in read("respondents.csv") if r["included"] == "1"}
    humans = [r for r, p in people.items() if p["type"] == "human"]
    models = [r for r, p in people.items() if p["type"] == "model"]

    # Open-ended questions -------------------------------------------------------------------
    by_family = defaultdict(lambda: [0, 0])
    for row in read("open_family_scores.csv"):
        if row["respondent"] in humans:
            by_family[row["family"]][0] += int(row["correct"])
            by_family[row["family"]][1] += int(row["total"])
    correct = sum(int(people[h]["open_correct"]) for h in humans)
    total = sum(int(people[h]["open_total"]) for h in humans)
    print(f"Human reference: n = {len(humans)}, accuracy {fmt(100 * correct / total)}% ({correct}/{total})")
    print("  per family: " + ", ".join(f"{f.split('-')[-1]} {fmt(100 * by_family[f][0] / by_family[f][1])}"
                                      for f in PO_FAMILIES))
    forms = {people[m]["form"] for m in models}
    for form in sorted(forms):
        on_form = [h for h in humans if people[h]["form"] == form]
        c = sum(int(people[h]["open_correct"]) for h in on_form)
        t = sum(int(people[h]["open_total"]) for h in on_form)
        print(f"Matched form {form}: humans (n = {len(on_form)}) {fmt(100 * c / t)}%; " + ", ".join(
            f"{m} {fmt(100 * int(people[m]['open_correct']) / int(people[m]['open_total']))}%"
            for m in models if people[m]["form"] == form))

    # CAPTCHA prototype ----------------------------------------------------------------------
    cap = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in read("captcha_responses.csv"):
        group = people.get(row["respondent"], {}).get("type")
        if group:
            cap[group][row["family"]][0] += int(row["exact_set_correct"])
            cap[group][row["family"]][1] += 1
    summary = []
    for family in ["E-BWSE", "E-ACT", "M-THW", "M-HAI"]:
        h = 100 * cap["human"][family][0] / cap["human"][family][1]
        m = 100 * cap["model"][family][0] / cap["model"][family][1]
        summary.append({"family": family, "human": fmt(h), "model": fmt(m), "gap_pp": fmt(h - m)})
    hc, ht = (sum(v[i] for v in cap["human"].values()) for i in (0, 1))
    mc, mt = (sum(v[i] for v in cap["model"].values()) for i in (0, 1))
    print(f"CAPTCHA exact-set accuracy: humans {fmt(100 * hc / ht)}% ({hc}/{ht}), "
          f"{len(models)}-VLM mean {fmt(100 * mc / mt)}% ({mc}/{mt}), gap {fmt(100 * hc / ht - 100 * mc / mt)} pp")
    for row in summary:
        print(f"  {row['family']}: human {row['human']}%, VLM {row['model']}%, G_f {row['gap_pp']} pp")
    for m in models:
        print(f"  {m}: {people[m]['captcha_correct']}/{people[m]['captcha_total']}")


if __name__ == "__main__":
    main()
