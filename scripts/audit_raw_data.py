"""Audit data/raw/punjabi_news_raw.csv quality & generate stratified spot-check CSV."""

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


def main() -> None:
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
    badge_re = re.compile(
        r"^(ਰਾਜਨੀਤੀ|ਖ਼ਬਰਾਂ|ਖੇਤੀਬਾੜੀ ਖ਼ਬਰਾਂ|ਖੇਡਾਂ|ਪੰਜਾਬ|ਬਿਜ਼ਨਸ|ਮਨੋਰੰਜਨ|ਸਿੱਖਿਆ)[^\s:]"
    )
    promo_re = re.compile(r"ਟੈਲੀਗ੍ਰਾਮ|ਜੁਆਇਨ ਕਰੋ|ਵਟਸਐਪ|ਸਬਸਕ੍ਰਾਈਬ")
    bad_url_re = re.compile(
        r"/photo-gallery/|/photos/|/album/|/web-stories/|/blog/|/short-videos?/", re.I
    )
    pipe_abp_re = re.compile(r"\|\s*ABP", re.I)

    print("ABP badge leaks:  ", sum(1 for r in rows if badge_re.search(r["headline"])))
    print("Promo links:      ", sum(1 for r in rows if promo_re.search(r["headline"])))
    print("Bad URLs:         ", sum(1 for r in rows if bad_url_re.search(r["url"])))
    print(
        "Contains '| ABP': ",
        sum(1 for r in rows if pipe_abp_re.search(r["headline"])),
        "(will be stripped in Phase 2 preprocessing)",
    )
    print("Contains '|':     ", sum(1 for r in rows if "|" in r["headline"]))

    wds = sorted(len(r["headline"].split()) for r in rows)
    print(f"\nWord len: min={wds[0]}, median={wds[len(wds)//2]}, max={wds[-1]}")

    print("\n=== SAMPLE HEADLINES PER SOURCE ===")
    for src in ["abp_punjabi", "tv9_punjabi", "punjabi_tribune", "punjabi_jagran", "jagbani", "ptc_news"]:
        sub = [r for r in rows if r["source"] == src]
        print(f"\n-- {src} ({len(sub)}) --")
        for r in sub[:3]:
            print(f"  [{r['label']}|{r.get('content_type','')}] {r['headline'][:95]}")

    # Generate stratified 100-headline spot-check CSV (SEED=42)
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

    spot_path = RAW_DATA_DIR / "spot_check_100.csv"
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
    main()
