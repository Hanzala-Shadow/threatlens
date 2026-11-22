"""Bounded, archive-only technical pilot. Emit aggregate evidence only."""
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from .data import domain_group
from .urls import normalize_url

HOSTS = ("www.nasa.gov", "www.gov.uk", "www.iana.org", "developer.mozilla.org",
         "www.ikea.com", "www.decathlon.com", "www.reuters.com", "www.bbc.com")
INDEX = "https://index.commoncrawl.org/CC-MAIN-2026-39-index?"
OUT = Path("url_explain/reports/phase-c12-pilot-evidence-v1.json")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch(url, cap, headers=None):
    opener = urllib.request.build_opener(NoRedirect())
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with opener.open(request, timeout=12) as response:
            return response.status, response.headers, response.read(cap)
    except urllib.error.HTTPError as error:
        error.close()
        return error.code, {}, b""
    except OSError:
        return "network_error", {}, b""


def index(params, cap=65536):
    status, _, raw = fetch(INDEX + urllib.parse.urlencode({"output": "json", **params}), cap)
    lines = raw.splitlines()
    if len(raw) == cap and not raw.endswith(b"\n"):
        lines = lines[:-1]
    rows = [json.loads(line) for line in lines if line.startswith(b"{")] if status == 200 else []
    return rows, {"status": status, "bytes": len(raw), "records": len(rows), "capped": len(raw) == cap}


def cell(row):
    url = urllib.parse.urlsplit(row["url"])
    return "/".join((url.scheme, "root" if url.path in ("", "/") else "deep",
                     "query" if url.query else "no-query"))


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def choose(host):
    rows, evidence = index({"url": host + "/", "matchType": "prefix", "page": 0})
    cells = defaultdict(list)
    for row in sorted(rows, key=lambda row: digest(row["timestamp"] + row["url"])):
        if row.get("filename") and urllib.parse.urlsplit(row["url"]).scheme in ("http", "https"):
            key = cell(row)
            if len(cells[key]) < 2 and all(r["url"] != row["url"] for r in cells[key]):
                cells[key].append(row)
    return [r for group in cells.values() for r in group], evidence


def archive(row):
    size, offset = int(row["length"]), int(row["offset"])
    end = offset + size - 1
    if not 0 < size <= 1_000_000 or not row["filename"].startswith("crawl-data/"):
        return "ineligible_pointer", 0, None
    status, headers, raw = fetch("https://data.commoncrawl.org/" + row["filename"], size,
                                 {"Range": f"bytes={offset}-{end}"})
    if status != 206 or not headers.get("Content-Range", "").startswith(f"bytes {offset}-{end}/"):
        return f"range_{status}", len(raw), None
    if len(raw) != size:
        return "truncated_range", len(raw), None
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            data = stream.read(8_000_001)
        warc, _, remainder = data.partition(b"\r\n\r\n")
        http, separator, body = remainder.partition(b"\r\n\r\n")
        if (len(data) > 8_000_000 or not warc.startswith(b"WARC/") or
                not http.startswith(b"HTTP/") or not separator):
            return "unverified_record", len(raw), None
        code = int(http.splitlines()[0].split()[1])
        if 300 <= code < 400:
            for line in http.splitlines()[1:]:
                if line.lower().startswith(b"location:"):
                    dest = urllib.parse.urljoin(row["url"], line.partition(b":")[2].strip().decode("latin1"))
                    return "redirect_header", len(raw), dest
            return "redirect_missing_location", len(raw), None
        return ("content" if body else "empty_body"), len(raw), None
    except (EOFError, OSError, ValueError):
        return "unverified_record", len(raw), None


def main():
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        groups = list(pool.map(choose, HOSTS))
        selected = [rows[i] for i in range(max(map(lambda group: len(group[0]), groups))) 
                    for rows, _ in groups if i < len(rows)][:96]
        captures = list(pool.map(archive, selected))
    outcomes = defaultdict(Counter)
    total = sum(meta["bytes"] for _, meta in groups)
    redirects = []
    for row, (status, nbytes, dest) in zip(selected, captures, strict=True):
        outcomes[cell(row)][status] += 1
        total += nbytes
        if dest:
            redirects.append(dest)
    followups = []
    for dest in list(dict.fromkeys(redirects))[:100-len(selected)]:
        if urllib.parse.urlsplit(dest).scheme not in ("http", "https"):
            continue
        rows, meta = index({"url": dest, "matchType": "exact"}, 4096)
        total += meta["bytes"]
        status, size, _ = archive(rows[0]) if rows else ("no_destination_capture", 0, None)
        total += size
        followups.append({"index": meta, "archive": status})
    urls, domains = set(), set()
    for row in selected:
        url = normalize_url(row["url"])
        if url:
            urls.add(digest(url))
            domains.add(digest(domain_group(url)))
    hit_urls, hit_domains, historical = set(), set(), 0
    with Path("artifacts/phase-c8/split-rows-v1.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            historical += 1
            if row["url_sha256"] in urls:
                hit_urls.add(row["url_sha256"])
            if row["domain_sha256"] in domains:
                hit_domains.add(row["domain_sha256"])
    with OUT.open("x", encoding="utf-8") as file:
        json.dump({"index": dict(zip(HOSTS, [meta for _, meta in groups])),
                   "selected": len(selected), "outcomes": outcomes, "followups": followups,
                   "response_body_bytes": total, "elapsed_seconds": round(time.monotonic()-start, 2),
                   "historical_rows": historical, "url_overlap": [len(hit_urls), len(urls)],
                   "domain_overlap": [len(hit_domains), len(domains)]}, file, indent=2)


if __name__ == "__main__":
    main()
