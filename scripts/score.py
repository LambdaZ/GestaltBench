#!/usr/bin/env python3
"""Score model responses on GestaltBench and rebuild Tables 4 and 5.

    python scripts/score.py                       # score the released responses
    python scripts/score.py --outputs my_runs/    # score your own <FAMILY>.csv files

Outputs go to results/scores/ by default:
    item_scores.csv      one row per (item, model) with the binary recognition score r_i
    table4_recognition.csv   per-family recognition rate S_f, Mean12 and MeanAB
    table5_auxiliary.csv     ACT/BWSE paired-description consistency and CCM Char-F1
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gestalt_scoring import RULES, han_chars, words  # noqa: E402

csv.field_size_limit(10**9)
ROOT = Path(__file__).resolve().parents[1]

PO_FAMILIES = ["R-FSPO", "R-CCE", "R-CCH", "E-ACT", "E-BWSE", "E-CBS", "E-DSV",
               "I-CCM", "I-AP", "M-THW", "M-THP", "M-HAI"]
ALL_FAMILIES = PO_FAMILIES + ["OA"]
MODELS = ["GPT-4o", "GPT-5.1", "GPT-5.5", "Gemini-2.5-Flash", "Gemini-2.5-Pro", "Gemini-3.5-Flash",
          "Qwen3.7-Plus", "GLM-5V-Turbo", "Llama-4-Maverick", "LLaVA-Next-110B", "Mistral-Large-3"]


def load_items(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        return {row["item_id"]: row for row in map(json.loads, handle)}


def load_outputs(folder: Path, family: str) -> list[dict]:
    path = folder / f"{family}.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(value: float, digits: int = 2) -> str:
    """Round half away from zero, as in the paper tables."""
    quantum = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------
# Auxiliary diagnostics
# ----------------------------------------------------------------------------

def jaccard(a: str, b: str) -> float:
    x, y = set(words(a)), set(words(b))
    return len(x & y) / len(x | y) if x and y else 0.0


def cosine(a: str, b: str) -> float:
    x, y = Counter(words(a)), Counter(words(b))
    dot = sum(x[w] * y[w] for w in x.keys() & y.keys())
    nx = sum(v * v for v in x.values()) ** 0.5
    ny = sum(v * v for v in y.values()) ** 0.5
    return dot / (nx * ny) if nx and ny else 0.0


def levenshtein_similarity(a: str, b: str) -> float:
    """1 - edit_distance / max_len at character level."""
    if not a and not b:
        return 1.0
    try:
        from rapidfuzz.distance import Levenshtein
        distance = Levenshtein.distance(a, b)
    except ImportError:  # pure-python fallback (slow)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        distance = prev[-1]
    return 1.0 - distance / max(len(a), len(b))


def pdc(a: str, b: str) -> float:
    return (jaccard(a, b) + cosine(a, b) + levenshtein_similarity(a, b)) / 3.0


def char_f1(target: str, response: str) -> float:
    t, r = han_chars(target), han_chars(response)
    hit = len(t & r)
    if not hit:
        return 0.0
    p, q = hit / len(r), hit / len(t)
    return 2 * p * q / (p + q)


# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, default=ROOT / "data" / "annotations.jsonl")
    parser.add_argument("--outputs", type=Path, default=ROOT / "results" / "model_outputs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "scores")
    parser.add_argument("--no-auxiliary", action="store_true", help="skip Table 5 diagnostics")
    args = parser.parse_args()

    items = load_items(args.annotations)
    responses: dict[str, dict[tuple[str, str], str]] = {}
    # S_f = 100 / N_f * sum(r_i) with N_f the number of items in the family: API errors,
    # empty responses and missing records all score 0.
    family_size = Counter(item["family"] for item in items.values())
    item_rows, hits, answered = [], defaultdict(int), defaultdict(int)
    models_seen: list[str] = []
    for family in ALL_FAMILIES:
        rule = RULES[family]
        responses[family] = {}
        for row in load_outputs(args.outputs, family):
            item = items[row["item_id"]]
            model = row["model"]
            if model not in models_seen:
                models_seen.append(model)
            ok = row.get("status", "ok") == "ok"
            score = int(ok and rule(item, row["response"]))
            answered[(family, model)] += 1
            hits[(family, model)] += score
            if ok:
                responses[family][(row["item_id"], model)] = row["response"]
            item_rows.append({"item_id": row["item_id"], "family": family, "model": model,
                              "status": row.get("status", "ok"), "recognized": score})
    write_csv(args.out / "item_scores.csv", item_rows, ["item_id", "family", "model", "status", "recognized"])

    models = [m for m in MODELS if m in models_seen] + [m for m in models_seen if m not in MODELS]

    def rate(family: str, model: str) -> float | None:
        if not answered.get((family, model)):
            return None
        return 100.0 * hits[(family, model)] / family_size[family]

    table4 = []
    for model in models:
        row = {"model": model}
        for family in ALL_FAMILIES:
            value = rate(family, model)
            row[family] = "" if value is None else fmt(value)
        po = [rate(f, model) for f in PO_FAMILIES]
        ab = [rate("E-ACT", model), rate("E-BWSE", model)]
        row["Mean12"] = fmt(statistics.mean(po)) if None not in po else ""
        row["MeanAB"] = fmt(statistics.mean(ab)) if None not in ab else ""
        if None not in ab and rate("OA", model) is not None:
            row["MeanAB_minus_OA"] = fmt(statistics.mean(ab) - rate("OA", model), 1)
        else:
            row["MeanAB_minus_OA"] = ""
        row["n_answered"] = json.dumps({f: answered.get((f, model), 0) for f in ALL_FAMILIES})
        table4.append(row)
    write_csv(args.out / "table4_recognition.csv", table4,
              ["model", *PO_FAMILIES, "OA", "MeanAB", "MeanAB_minus_OA", "Mean12", "n_answered"])

    if not args.no_auxiliary:
        table5 = []
        for model in models:
            row = {"model": model}
            for family, column in (("E-ACT", "ACT_PDC"), ("E-BWSE", "BWSE_PDC")):
                values = []
                for (item_id, m), text in responses[family].items():
                    if m != model:
                        continue
                    source = responses["OA"].get((items[item_id]["oa_source_id"], model))
                    if source is not None:
                        values.append(pdc(text, source))
                row[column] = f"{statistics.mean(values):.3f}" if values else ""
            f1 = [char_f1(items[i]["target"], text) for (i, m), text in responses["I-CCM"].items()
                  if m == model and items[i]["language"] == "zh"]
            row["CCM_CharF1"] = f"{statistics.mean(f1):.3f}" if f1 else ""
            table5.append(row)
        write_csv(args.out / "table5_auxiliary.csv", table5, ["model", "ACT_PDC", "BWSE_PDC", "CCM_CharF1"])

    width = max(len(m) for m in models)
    print(f"{'model':<{width}}  " + " ".join(f"{f.split('-')[-1]:>6}" for f in ALL_FAMILIES) + "  Mean12")
    for row in table4:
        print(f"{row['model']:<{width}}  " + " ".join(f"{row[f]:>6}" for f in ALL_FAMILIES) + f"  {row['Mean12']:>6}")
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
