"""Clean AI/data/emails.json and recognize public poster images locally on macOS."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from email.utils import format_datetime, parsedate_to_datetime
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent.parent))

from AI.transformer.find_date import find_all_dates
from AI.transformer.find_time import find_all_times

SOURCE = HERE.parent / "data" / "emails.json"
OUTPUT = HERE / "emails_cleaned.json"
PRINCETON = ZoneInfo("America/New_York")
FOOTER = re.compile(r"\bthis email was instantly\b", re.I)
SENDER = re.compile(r"<\s*hoagie@princeton\.edu\s*>", re.I)
IMAGE_LINK = re.compile(r"\.(?:png|jpe?g|gif|webp)(?:[?#]|$)", re.I)


class PosterSources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = {}
        self.unavailable = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            url = attrs.get("src") or ""
        elif tag == "a" and IMAGE_LINK.search(attrs.get("href") or ""):
            url = attrs["href"]
        else:
            return
        url = url.strip()
        parts = urlsplit(url)
        if parts.hostname == "ci3.googleusercontent.com" and parts.fragment.startswith(("https://", "http://")):
            # Gmail's proxy appends the original image URL after '#'.
            self.urls.setdefault(parts.fragment, url.partition("#")[0])
            return
        if parts.hostname in {"fonts.gstatic.com", "images.emojiterra.com", "mailtrack.io"}:
            return
        if parts.scheme in {"https", "http"} and parts.hostname:
            self.urls.setdefault(url, None)
        else:
            self.unavailable += 1


def recognize(url, cache, executable):
    key = sha256(url.encode()).hexdigest()
    saved = cache / (key + ".json")
    if saved.exists():
        return json.loads(saved.read_text())
    with NamedTemporaryFile(dir=cache) as image:
        result = subprocess.run([
            "curl", "-q", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=http,https", "--proto-redir", "=http,https", "--max-redirs", "5",
            "--connect-timeout", "8", "--max-time", "30", "--retry", "2",
            "--max-filesize", "33554432", "--output", image.name, "--", url,
        ], capture_output=True)
        if result.returncode:
            return "download failed", ""
        try:
            result = subprocess.run([executable, image.name], capture_output=True, text=True, timeout=90)
        except subprocess.TimeoutExpired:
            return "OCR timeout", ""
        if result.returncode:
            return "unreadable image", ""
        text = result.stdout.strip()
    if "image you are requesting does not exist" in " ".join(text.lower().split()):
        return "removed image", ""
    outcome = ("text" if text else "no recognized text", text)
    with NamedTemporaryFile(mode="w", dir=cache, delete=False) as tmp:
        json.dump(outcome, tmp)
    Path(tmp.name).replace(saved)
    return outcome


def clean(cache, workers):
    cache.mkdir(parents=True, exist_ok=True)
    executable = cache / "poster_ocr"
    subprocess.run(["swiftc", "-O", str(HERE / "poster_ocr.swift"), "-o", executable], check=True)
    rows = json.loads(SOURCE.read_text())
    sources = []
    urls = {}
    unavailable = 0
    for row in rows:
        parser = PosterSources()
        parser.feed(row.pop("html"))
        parser.close()
        sources.append(list(parser.urls))
        for url, fallback in parser.urls.items():
            urls[url] = urls.get(url) or fallback
        unavailable += parser.unavailable
        row["Body"] = FOOTER.split(row["Body"], maxsplit=1)[0].rstrip()
        row["From"] = SENDER.sub("", row["From"]).strip()
        date = parsedate_to_datetime(row["Date"])
        if date.utcoffset() is None:
            raise ValueError(f"Missing source time zone for {row['email_id']}")
        row["Date"] = format_datetime(date.astimezone(PRINCETON))

    def process(url):
        status, text = recognize(url, cache, executable)
        if urls[url] and not text:
            alt_status, alt_text = recognize(urls[url], cache, executable)
            if alt_text:
                return alt_status, alt_text
        return status, text

    results = {}
    print(f"Reading {len(urls)} unique image sources", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        pending = {pool.submit(process, url): url for url in urls}
        for future in as_completed(pending):
            results[pending[future]] = future.result()
            if len(results) % 100 == 0:
                print(f"{len(results)}/{len(urls)}", flush=True)
    for row, image_urls in zip(rows, sources):
        texts = dict.fromkeys(results[url][1] for url in image_urls if results[url][1])
        row["poster_text"] = "\n\n".join(texts)
        text = row["Subject"] + "\n" + row["Body"]
        dates = find_all_dates(text, row["Date"], poster_text=row["poster_text"])
        times = find_all_times(text, poster_text=row["poster_text"])
        row["extracted_dates"] = [asdict(match) for match in dates]
        row["extracted_times"] = [asdict(match) for match in times]
    with NamedTemporaryFile(mode="w", dir=HERE, delete=False, encoding="utf-8") as tmp:
        json.dump(rows, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(OUTPUT)
    print(dict(Counter(status for status, _ in results.values())))
    print(f"{unavailable} image references without a downloadable source")
    print(f"{sum(bool(row['poster_text']) for row in rows)} emails with OCR text out of {len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Reuse recognized images across runs")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        clean(args.cache or Path(scratch), args.workers)
