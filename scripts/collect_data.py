"""Clean, polite, multi-portal Punjabi news headline collector (Phase 1 / Task 1).

Collects public Gurmukhi news headlines across the 6 exact PDF target classes:
  Politics, Sports, Agriculture, Entertainment, Business, Education

Built with strict data-quality and anti-source-bias safeguards:
  - Extracts ONLY headline text elements (no concatenated card badge divs).
  - Strictly whitelists article URL paths per portal/class (no sidebar/menu,
    /photo-gallery/, /web-stories/, /blog/, /author/, or promo links).
  - Targets >= 2 independent robots.txt-allowed portals per class with
    per-portal caps so no single portal dominates classes that have multiple
    paginating sources.
  - Logs content_type ('article' vs 'video'), robots.txt status, per-class &
    per-source counts, source x class cross-tab, timestamps, and SHA-256 hash.

Usage (requires internet access):
  python scripts/collect_data.py --collect --target-per-class 600
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from lxml import html as lxml_html

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    RAW_CSV_PATH,
    REQUEST_DELAY_MAX_SEC,
    REQUEST_DELAY_MIN_SEC,
    REQUEST_TIMEOUT_SEC,
    SEED,
    SOURCE_METADATA_PATH,
    TARGET_CLASSES,
    TARGET_PER_CLASS,
    USER_AGENT,
    ensure_directories,
)

GURMUKHI_RE = re.compile(r"[\u0A00-\u0A7F]")
WHITESPACE_RE = re.compile(r"\s+")

GLOBAL_URL_DENY_PATTERNS = re.compile(
    r"/photo-gallery/|/photos/|/album/|/web-stories/|/short-videos?/"
    r"|/blog/|/author/|/tag/|/epaper|/gallery|/contactus|/about"
    r"|telegram|whatsapp|facebook\.com|instagram\.com|twitter\.com|youtube\.com",
    re.I,
)

PROMO_TEXT_PATTERNS = re.compile(
    r"ਟੈਲੀਗ੍ਰਾਮ|ਜੁਆਇਨ ਕਰੋ|ਵਟਸਐਪ|ਸਬਸਕ੍ਰਾਈਬ|ਇੱਥੇ ਕਲਿੱਕ ਕਰੋ|ਹੋਰ ਪੜ੍ਹੋ|ਵੀਡੀਓ ਦੇਖੋ$",
    re.I,
)

# Each job describes a verified portal/section/URL-whitelist combination.
# Order balances multi-portal sources BEFORE filling remainder up to target_per_class.
COLLECTION_JOBS: List[Dict] = [
    # ---------- POLITICS ----------
    {
        "source": "ptc_news",
        "label": "Politics",
        "url": "https://www.ptcnews.tv/politics-punjabi-news",
        "robots_url": "https://www.ptcnews.tv/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://(?:www\.)?ptcnews\.tv/(?:news-in-punjabi|politics|nation)/",
        "portal_cap": 100,
    },
    {
        "source": "ptc_news",
        "label": "Politics",
        "url": "https://www.ptcnews.tv/politics/punjab",
        "robots_url": "https://www.ptcnews.tv/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://(?:www\.)?ptcnews\.tv/(?:news-in-punjabi|politics|nation)/",
        "portal_cap": 100,
    },
    {
        "source": "abp_punjabi",
        "label": "Politics",
        "url": "https://punjabi.abplive.com/news/politics/feed",
        "robots_url": "https://punjabi.abplive.com/robots.txt",
        "mode": "rss",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://punjabi\.abplive\.com/",
        "portal_cap": 600,
    },
    {
        "source": "abp_punjabi",
        "label": "Politics",
        "url": "https://punjabi.abplive.com/news/politics",
        "robots_url": "https://punjabi.abplive.com/robots.txt",
        "mode": "abp_cards",
        "start_page": 2,
        "max_pages": 32,
        "page_pattern": "{url}/page-{page}",
        "allow_re": r"^https?://punjabi\.abplive\.com/(?:news|videos)/(?:politics|news|district|punjab|india)?",
        "allow_videos": True,
        "portal_cap": 600,
    },
    # ---------- SPORTS ----------
    {
        "source": "punjabi_tribune",
        "label": "Sports",
        "url": "https://www.punjabitribuneonline.com/news/sports/",
        "robots_url": "https://www.punjabitribuneonline.com/robots.txt",
        "mode": "heading_any",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://www\.punjabitribuneonline\.com/news/sports/[^/]+",
        "portal_cap": 100,
    },
    {
        "source": "jagbani",
        "label": "Sports",
        "url": "https://jagbani.punjabkesari.in/sports",
        "robots_url": "https://jagbani.punjabkesari.in/robots.txt",
        "mode": "anchor_strict",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://jagbani\.punjabkesari\.in/sports/news/",
        "portal_cap": 100,
    },
    {
        "source": "punjabi_jagran",
        "label": "Sports",
        "url": "https://www.punjabijagran.com/sports-news-punjabi.html",
        "robots_url": "https://www.punjabijagran.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://www\.punjabijagran\.com/sports/",
        "portal_cap": 100,
    },
    {
        "source": "tv9_punjabi",
        "label": "Sports",
        "url": "https://tv9punjabi.com/sports",
        "robots_url": "https://tv9punjabi.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 24,
        "page_pattern": "{url}/page/{page}",
        "allow_re": r"^https?://tv9punjabi\.com/sports/",
        "portal_cap": 270,
    },
    {
        "source": "abp_punjabi",
        "label": "Sports",
        "url": "https://punjabi.abplive.com/sports",
        "robots_url": "https://punjabi.abplive.com/robots.txt",
        "mode": "abp_cards",
        "start_page": 2,
        "max_pages": 22,
        "page_pattern": "{url}/page-{page}",
        "allow_re": r"^https?://punjabi\.abplive\.com/sports/",
        "portal_cap": 290,
    },
    # ---------- AGRICULTURE ----------
    {
        "source": "punjabi_tribune",
        "label": "Agriculture",
        "url": "https://www.punjabitribuneonline.com/news/agriculture/",
        "robots_url": "https://www.punjabitribuneonline.com/robots.txt",
        "mode": "heading_any",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://www\.punjabitribuneonline\.com/news/agriculture/[^/]+",
        "portal_cap": 100,
    },
    {
        "source": "punjabi_jagran",
        "label": "Agriculture",
        "url": "https://www.punjabijagran.com/agriculture-news-punjabi.html",
        "robots_url": "https://www.punjabijagran.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://www\.punjabijagran\.com/agriculture/",
        "portal_cap": 100,
    },
    {
        "source": "tv9_punjabi",
        "label": "Agriculture",
        "url": "https://tv9punjabi.com/agriculture",
        "robots_url": "https://tv9punjabi.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 24,
        "page_pattern": "{url}/page/{page}",
        "allow_re": r"^https?://tv9punjabi\.com/agriculture/",
        "portal_cap": 280,
    },
    {
        "source": "abp_punjabi",
        "label": "Agriculture",
        "url": "https://punjabi.abplive.com/news/agriculture",
        "robots_url": "https://punjabi.abplive.com/robots.txt",
        "mode": "abp_cards",
        "start_page": 2,
        "max_pages": 25,
        "page_pattern": "{url}/page-{page}",
        "allow_re": r"^https?://punjabi\.abplive\.com/news/agriculture/",
        "portal_cap": 300,
    },
    # ---------- ENTERTAINMENT ----------
    {
        "source": "punjabi_jagran",
        "label": "Entertainment",
        "url": "https://www.punjabijagran.com/entertainment-news-punjabi.html",
        "robots_url": "https://www.punjabijagran.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://www\.punjabijagran\.com/entertainment/",
        "portal_cap": 100,
    },
    {
        "source": "tv9_punjabi",
        "label": "Entertainment",
        "url": "https://tv9punjabi.com/entertainment",
        "robots_url": "https://tv9punjabi.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 24,
        "page_pattern": "{url}/page/{page}",
        "allow_re": r"^https?://tv9punjabi\.com/entertainment/",
        "portal_cap": 295,
    },
    {
        "source": "abp_punjabi",
        "label": "Entertainment",
        "url": "https://punjabi.abplive.com/entertainment",
        "robots_url": "https://punjabi.abplive.com/robots.txt",
        "mode": "abp_cards",
        "start_page": 2,
        "max_pages": 25,
        "page_pattern": "{url}/page-{page}",
        "allow_re": r"^https?://punjabi\.abplive\.com/entertainment/",
        "portal_cap": 300,
    },
    # ---------- BUSINESS ----------
    {
        "source": "punjabi_tribune",
        "label": "Business",
        "url": "https://www.punjabitribuneonline.com/news/business",
        "robots_url": "https://www.punjabitribuneonline.com/robots.txt",
        "mode": "heading_any",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://www\.punjabitribuneonline\.com/news/business/[^/]+",
        "portal_cap": 100,
    },
    {
        "source": "jagbani",
        "label": "Business",
        "url": "https://jagbani.punjabkesari.in/business",
        "robots_url": "https://jagbani.punjabkesari.in/robots.txt",
        "mode": "anchor_strict",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://jagbani\.punjabkesari\.in/business/news/",
        "portal_cap": 100,
    },
    {
        "source": "punjabi_jagran",
        "label": "Business",
        "url": "https://www.punjabijagran.com/business-news-punjabi.html",
        "robots_url": "https://www.punjabijagran.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://www\.punjabijagran\.com/business/",
        "portal_cap": 100,
    },
    {
        "source": "tv9_punjabi",
        "label": "Business",
        "url": "https://tv9punjabi.com/business",
        "robots_url": "https://tv9punjabi.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 24,
        "page_pattern": "{url}/page/{page}",
        "allow_re": r"^https?://tv9punjabi\.com/business/",
        "portal_cap": 270,
    },
    {
        "source": "abp_punjabi",
        "label": "Business",
        "url": "https://punjabi.abplive.com/business",
        "robots_url": "https://punjabi.abplive.com/robots.txt",
        "mode": "abp_cards",
        "start_page": 2,
        "max_pages": 25,
        "page_pattern": "{url}/page-{page}",
        "allow_re": r"^https?://punjabi\.abplive\.com/business/",
        "portal_cap": 290,
    },
    # ---------- EDUCATION ----------
    {
        "source": "punjabi_jagran",
        "label": "Education",
        "url": "https://www.punjabijagran.com/education-news-punjabi.html",
        "robots_url": "https://www.punjabijagran.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 1,
        "page_pattern": "{url}",
        "allow_re": r"^https?://www\.punjabijagran\.com/education/",
        "portal_cap": 100,
    },
    {
        "source": "tv9_punjabi",
        "label": "Education",
        "url": "https://tv9punjabi.com/career-education",
        "robots_url": "https://tv9punjabi.com/robots.txt",
        "mode": "heading_h3",
        "start_page": 1,
        "max_pages": 24,
        "page_pattern": "{url}/page/{page}",
        "allow_re": r"^https?://tv9punjabi\.com/career-education/",
        "portal_cap": 295,
    },
    {
        "source": "abp_punjabi",
        "label": "Education",
        "url": "https://punjabi.abplive.com/news/education",
        "robots_url": "https://punjabi.abplive.com/robots.txt",
        "mode": "abp_cards",
        "start_page": 2,
        "max_pages": 25,
        "page_pattern": "{url}/page-{page}",
        "allow_re": r"^https?://punjabi\.abplive\.com/news/education/",
        "portal_cap": 300,
    },
]


def clean_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text or "").strip()


def is_valid_headline(text: str) -> bool:
    if len(text) < 20 or len(text) > 260:
        return False
    if len(text.split()) < 4:
        return False
    if len(GURMUKHI_RE.findall(text)) < 8:
        return False
    if PROMO_TEXT_PATTERNS.search(text):
        return False
    return True


def check_robots_cached(
    cache: Dict[str, Tuple[bool, str]], robots_url: str, target_url: str
) -> Tuple[bool, str]:
    key = f"{robots_url}|{target_url}"
    if key in cache:
        return cache[key]
    rp = urllib.robotparser.RobotFileParser()
    try:
        req = urllib.request.Request(robots_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
            content = resp.read().decode("utf-8", errors="ignore")
        rp.parse(content.splitlines())
        allowed = rp.can_fetch(USER_AGENT, target_url)
        res = (allowed, "allowed" if allowed else "disallowed_by_robots")
    except Exception as exc:
        res = (False, f"robots_check_error: {type(exc).__name__}: {exc}")
    cache[key] = res
    return res


def fetch_text(url: str, retries: int = 2) -> Optional[str]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "pa,en-US;q=0.7,en;q=0.5",
    }
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
                if resp.status != 200:
                    return None
                return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            print(f"    [WARN] Failed to fetch {url}: {exc}")
            return None
    return None


def extract_items(
    raw_text: str, base_url: str, mode: str, allow_re: str, allow_videos: bool = False
) -> List[Tuple[str, str, str]]:
    """Return clean (headline, abs_url, content_type) tuples strictly filtered by URL."""
    allow_pat = re.compile(allow_re, re.I)
    out: List[Tuple[str, str, str]] = []
    seen = set()

    def maybe_add(headline: str, href: str) -> None:
        text = clean_whitespace(headline)
        if not text or not href:
            return
        abs_url = urllib.parse.urljoin(base_url, href.strip())
        if GLOBAL_URL_DENY_PATTERNS.search(abs_url):
            return
        if not allow_pat.search(abs_url):
            return
        is_video = "/videos/" in abs_url.lower()
        if is_video and not allow_videos:
            return
        if not is_valid_headline(text):
            return
        if abs_url in seen or text in seen:
            return
        seen.add(abs_url)
        seen.add(text)
        out.append((text, abs_url, "video" if is_video else "article"))

    if mode == "rss":
        try:
            root = ET.fromstring(raw_text)
        except ET.ParseError:
            return []
        for item in root.findall(".//item"):
            title_el = item.find("title")
            link_el = item.find("link")
            if title_el is not None and link_el is not None:
                maybe_add(title_el.text or "", link_el.text or "")
        return out

    try:
        doc = lxml_html.fromstring(raw_text)
    except Exception:
        return []

    if mode == "abp_cards":
        # Extract ONLY the headline wrap div (excludes <div class="story-labels"> badge!)
        for a in doc.xpath("//a[contains(@class,'pagination-story') and @href]"):
            wraps = a.xpath(".//div[contains(@class,'pagination-story-wrap')]")
            if not wraps:
                continue
            maybe_add(wraps[0].text_content(), a.get("href") or "")
    elif mode == "heading_h3":
        for h in doc.xpath("//h3"):
            links = h.xpath(".//a[@href]") or h.xpath("ancestor::a[@href]")
            if not links:
                continue
            maybe_add(h.text_content(), links[0].get("href") or "")
    elif mode == "heading_any":
        for a in doc.xpath("//h1//a[@href] | //h2//a[@href] | //h3//a[@href] | //h4//a[@href]"):
            maybe_add(a.text_content(), a.get("href") or "")
    elif mode == "anchor_strict":
        for a in doc.xpath("//a[@href]"):
            maybe_add(a.text_content(), a.get("href") or "")

    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_collect(target_per_class: int) -> None:
    random.seed(SEED)
    ensure_directories()
    started_at = datetime.now(timezone.utc).isoformat()

    rows: List[Dict[str, str]] = []
    seen_urls = set()
    seen_headlines = set()
    class_counts = Counter()
    source_counts = Counter()
    content_type_counts = Counter()
    source_class_crosstab: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    source_class_counts = Counter()
    robots_cache: Dict[str, Tuple[bool, str]] = {}
    robots_log: Dict[str, Dict[str, str]] = defaultdict(dict)

    print(f"=== Clean Multi-Portal Collection (target_per_class={target_per_class}) ===")

    for job in COLLECTION_JOBS:
        src = job["source"]
        label = job["label"]
        url = job["url"]
        if class_counts[label] >= target_per_class:
            continue
        if source_class_counts[(src, label)] >= job["portal_cap"]:
            continue

        allowed, rstatus = check_robots_cached(robots_cache, job["robots_url"], url)
        robots_log[src][label] = rstatus
        if not allowed:
            print(f"  [{src} | {label}] SKIPPED ({rstatus})")
            continue

        print(f"\n[{src} | {label}] {url} (mode={job['mode']}, cap={job['portal_cap']})")
        added_job = 0
        end_page = job["start_page"] + job["max_pages"]
        for page in range(job["start_page"], end_page):
            if (
                class_counts[label] >= target_per_class
                or source_class_counts[(src, label)] >= job["portal_cap"]
            ):
                break
            page_url = url if (page == 1 and job["start_page"] == 1) else job["page_pattern"].format(url=url, page=page)
            raw_text = fetch_text(page_url)
            if not raw_text:
                break
            items = extract_items(
                raw_text=raw_text,
                base_url=url,
                mode=job["mode"],
                allow_re=job["allow_re"],
                allow_videos=job.get("allow_videos", False),
            )
            if not items:
                print(f"  page {page}: 0 valid items (stopping)")
                break

            new_on_page = 0
            now_iso = datetime.now(timezone.utc).isoformat()
            for headline, item_url, ctype in items:
                if item_url in seen_urls or headline in seen_headlines:
                    continue
                seen_urls.add(item_url)
                seen_headlines.add(headline)
                rows.append(
                    {
                        "id": f"pn_{len(rows) + 1:05d}",
                        "headline": headline,
                        "label": label,
                        "content_type": ctype,
                        "raw_section": url,
                        "source": src,
                        "url": item_url,
                        "collected_at": now_iso,
                    }
                )
                class_counts[label] += 1
                source_counts[src] += 1
                content_type_counts[ctype] += 1
                source_class_crosstab[src][label] += 1
                source_class_counts[(src, label)] += 1
                added_job += 1
                new_on_page += 1
                if (
                    class_counts[label] >= target_per_class
                    or source_class_counts[(src, label)] >= job["portal_cap"]
                ):
                    break

            print(
                f"  page {page}: +{new_on_page} "
                f"(src_cls={source_class_counts[(src, label)]}, cls_total={class_counts[label]})"
            )
            if new_on_page == 0:
                break
            time.sleep(random.uniform(REQUEST_DELAY_MIN_SEC, REQUEST_DELAY_MAX_SEC))

        print(f"  -> added from job: {added_job}")

    fieldnames = [
        "id",
        "headline",
        "label",
        "content_type",
        "raw_section",
        "source",
        "url",
        "collected_at",
    ]
    with RAW_CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    finished_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "project": "UCS551 Punjabi News Classification (Short Headlines)",
        "collection_version": "v2_clean_multiportal",
        "target_classes": TARGET_CLASSES,
        "collection_started_at": started_at,
        "collection_finished_at": finished_at,
        "total_raw_rows": len(rows),
        "class_counts": {lbl: class_counts[lbl] for lbl in TARGET_CLASSES},
        "source_counts": dict(source_counts),
        "content_type_counts": dict(content_type_counts),
        "source_x_class_crosstab": {k: dict(v) for k, v in source_class_crosstab.items()},
        "robots_check": {k: dict(v) for k, v in robots_log.items()},
        "safeguards_applied": [
            "Extracted ONLY headline text elements (eliminated ABP story-labels badge concatenation).",
            "Strict per-portal/class URL whitelisting (removed jagbani/abp sidebar & cross-section contamination).",
            "Excluded photo galleries, web stories, blogs, author/tag pages, and promo UI links.",
            "Balanced multi-portal caps (up to 5 independent robots.txt-allowed portals).",
            "Tracked content_type ('article' vs 'video') for transparency in Phase 2/9.",
        ],
        "raw_csv_path": str(RAW_CSV_PATH.relative_to(PROJECT_ROOT)),
        "raw_csv_sha256": sha256_file(RAW_CSV_PATH) if RAW_CSV_PATH.exists() else None,
        "ethics_and_privacy": (
            "Publicly accessible news headlines only; zero PII/user comments; "
            "robots.txt checked and polite 1-2s rate limiting applied."
        ),
    }
    SOURCE_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n=== DONE ===\nSaved {len(rows)} clean raw rows to {RAW_CSV_PATH}")
    print("Class counts:", dict(class_counts))
    print("Source counts:", dict(source_counts))
    print("Content types:", dict(content_type_counts))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean multi-portal Punjabi news collector")
    parser.add_argument("--collect", action="store_true", help="Run full polite collection")
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=TARGET_PER_CLASS,
        help="Target headlines per class (default 600 -> 3,600 total)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.collect:
        run_collect(target_per_class=args.target_per_class)
    else:
        print("Use --collect [--target-per-class 600]")
