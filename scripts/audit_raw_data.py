"""Audit data/raw/punjabi_news_raw.csv quality & optionally generate spot-check CSV.

Safe to re-run: will NOT overwrite an already-populated data/raw/spot_check_100.csv
unless --regenerate-spot-check is explicitly passed.
"""

import argparse
import collections
import csv
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_CSV_PATH, RAW_DATA_DIR, SEED, TARGET_CLASSES  # noqa: E402


def main(regenerate_spot_check: bool = False) -> None:
    with RAW_CSV_PATH.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print("=== v2 RAW DATASET AUDIT ===")
    print("Total rows:", len(rows))
    print("Columns:", list(rows[0].keys()) if rows else [])
    print("Null/blank headlines:", sum(1 for r in rows if not r["headline"].strip()))

    by_hl = collections.defaultdict(set)
    for r in rows:
        by_hl[r["headline"].strip()].add(r["label"])
    print("Exact dupes:", len(rows) - len(by_hl))
    print("Multi-label conflicts:", sum(1 for ls in by_hl.values() if len(ls) > 1))
    print("Dup URLs:", len(rows) - len({r["url"] for r in rows}))

    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\u0A00-\u0A7F\s]", "", s)).strip().lower()
    print("Punct-stripped dupes:", len(rows) - len({norm(r["headline"]) for r in rows}))

    print("\n=== SOURCE x CLASS CROSSTAB ===")
    ct = collections.defaultdict(collections.Counter)
    for r in rows:
        ct[r["label"]][r["source"]] += 1
    for lbl in TARGET_CLASSES:
        print(f"  {lbl:<14} total={sum(ct[lbl].values()):<4} {dict(ct[lbl])}")

    print("\n=== CONTENT TYPE BY CLASS ===")
    ctc = collections.defaultdict(collections.Counter)
    for r in rows:
        ctc[r["label"]][r.get("content_type", "unknown")] += 1
    for lbl in TARGET_CLASSES:
        print(f"  {lbl:<14} {dict(ctc[lbl])}")

    print("\n=== BADGE LEAKAGE & CONTAMINATION CHECK ===")
    # Negative lookahead avoids false positives on legitimate Punjabi words (e.g., ਪੰਜਾਬੀ, ਪੰਜਾਬੀਆਂ)
    badge_re = re.compile(
        r"^(ਰਾਜਨੀਤੀ|ਖ਼ਬਰਾਂ|ਖੇਤੀਬਾੜੀ ਖ਼ਬਰਾਂ|ਖੇਡਾਂ|ਪੰਜਾਬ|ਬਿਜ਼ਨਸ|ਮਨੋਰੰਜਨ|ਸਿੱਖਿਆ)(?!ੀ|ੀਆਂ|ਾ|ੋ|ਾਂ|ੈ|\s|:|-|\|)"
    )
    promo_re = re.compile(r"ਟੈਲੀਗ੍ਰਾਮ|ਜੁਆਇਨ ਕਰੋ|ਵਟਸਐਪ|ਸਬਸਕ੍ਰਾਈਬ")
    bad_url_re = re.compile(
        r"/photo-gallery/|/photos/|/album/|/web-stories/|/blog/|/short-videos?/", re.I
    )
    pipe_abp_re = re.compile(r"\|\s*ABP", re.I)
    social_re = re.compile(r"Facebook\s+Tumblr", re.I)

    print(
        "ABP badge leaks:       ",
        sum(1 for r in rows if r["source"] == "abp_punjabi" and badge_re.search(r["headline"])),
    )
    print("Promo links:           ", sum(1 for r in rows if promo_re.search(r["headline"])))
    print("Bad URLs:              ", sum(1 for r in rows if bad_url_re.search(r["url"])))
    print(
        "Contains '| ABP':      ",
        sum(1 for r in rows if pipe_abp_re.search(r["headline"])),
        "(strip in Phase 2)",
    )
    print("Contains '|':          ", sum(1 for r in rows if "|" in r["headline"]))
    print(
        "Jagbani social share:  ",
        sum(1 for r in rows if social_re.search(r["headline"])),
        "(strip in Phase 2)",
    )

    wds = sorted(len(r["headline"].split()) for r in rows)
    print(f"\nWord len: min={wds[0]}, median={wds[len(wds)//2]}, max={wds[-1]}")

    spot_path = RAW_DATA_DIR / "spot_check_100.csv"
    if spot_path.exists() and not regenerate_spot_check:
        with spot_path.open("r", encoding="utf-8-sig") as f:
            spot_rows = list(csv.DictReader(f))
        filled = sum(1 for r in spot_rows if r.get("verified_correct", "").strip())
        print(
            f"\nExisting spot_check_100.csv preserved ({len(spot_rows)} rows, "
            f"{filled} verified). Pass --regenerate-spot-check to overwrite."
        )
        return

    rng = random.Random(SEED)
    per_lbl = {
        "Politics": 17,
        "Sports": 17,
        "Agriculture": 16,
        "Entertainment": 16,
        "Business": 17,
        "Education": 17,
    }
    spot = []
    for lbl, k in per_lbl.items():
        pool = [r for r in rows if r["label"] == lbl]
        spot.extend(rng.sample(pool, min(k, len(pool))))

    with spot_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "label",
                "source",
                "content_type",
                "headline",
                "url",
                "verified_correct",
                "notes",
            ],
        )
        w.writeheader()
        for r in spot:
            w.writerow(
                {
                    "id": r["id"],
                    "label": r["label"],
                    "source": r["source"],
                    "content_type": r.get("content_type", ""),
                    "headline": r["headline"],
                    "url": r["url"],
                    "verified_correct": "",
                    "notes": "",
                }
            )
    print(f"\nSaved stratified spot-check sample ({len(spot)} rows) to {spot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit raw Punjabi news CSV")
    parser.add_argument(
        "--regenerate-spot-check",
        action="store_true",
        help="Overwrite existing spot_check_100.csv with a fresh random sample",
    )
    args = parser.parse_args()
    main(regenerate_spot_check=args.regenerate_spot_check)
