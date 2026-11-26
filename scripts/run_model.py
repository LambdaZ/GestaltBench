#!/usr/bin/env python3
"""Query a vision-language model on GestaltBench through an OpenAI-compatible chat endpoint.

    export GB_API_KEY=...            # read from the environment, never stored
    python scripts/run_model.py --base-url https://<endpoint>/v1 --model <model-id> \
        --name MyModel --out my_runs/ [--families E-ACT,M-THW] [--limit 20]

Every item receives the single instruction used in the paper ("Describe the image in detail"),
temperature 0.2 and at most 1,024 output tokens. Responses are written to
<out>/<FAMILY>.csv in the same format as results/model_outputs/, so they can be scored with
    python scripts/score.py --outputs my_runs/
Re-running skips items that already have an "ok" response.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Describe the image in detail."
FIELDS = ["item_id", "model", "status", "response"]


def image_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def query(args, path: Path) -> tuple[str, str]:
    body = {
        "model": args.model,
        "temperature": 0.2,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": image_url(path)}},
        ]}],
    }
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('GB_API_KEY', '')}"},
    )
    for attempt in range(args.retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                text = json.load(response)["choices"][0]["message"]["content"] or ""
            return ("ok" if text.strip() else "empty"), text
        except Exception as error:  # network or API error: back off and retry
            if attempt == args.retries:
                return "api_error", ""
            time.sleep(2 ** attempt)
    return "api_error", ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="model id sent to the endpoint")
    parser.add_argument("--name", help="model name written to the output files (default: --model)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--families", default="", help="comma-separated family codes (default: all)")
    parser.add_argument("--limit", type=int, default=0, help="first N items per family (for a quick test)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    name = args.name or args.model

    with (ROOT / "data" / "annotations.jsonl").open(encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle]
    wanted = set(filter(None, args.families.split(",")))
    by_family: dict[str, list[dict]] = {}
    for item in items:
        if not wanted or item["family"] in wanted:
            by_family.setdefault(item["family"], []).append(item)

    args.out.mkdir(parents=True, exist_ok=True)
    for family, family_items in by_family.items():
        if args.limit:
            family_items = family_items[:args.limit]
        path = args.out / f"{family}.csv"
        rows = {}
        if path.exists():
            with path.open(encoding="utf-8", newline="") as handle:
                rows = {(r["item_id"], r["model"]): r for r in csv.DictReader(handle)}
        todo = [it for it in family_items if rows.get((it["item_id"], name), {}).get("status") != "ok"]
        print(f"{family}: {len(todo)} items to query")
        with ThreadPoolExecutor(args.workers) as pool:
            results = pool.map(lambda it: (it, query(args, ROOT / "data" / it["image"])), todo)
            for item, (status, text) in results:
                rows[(item["item_id"], name)] = {"item_id": item["item_id"], "model": name,
                                                 "status": status, "response": text}
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(sorted(rows.values(), key=lambda r: (r["item_id"], r["model"])))


if __name__ == "__main__":
    main()
