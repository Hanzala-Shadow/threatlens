"""Offline text, email, and URL extraction. No submitted content is fetched."""

import os
import re
import stat
from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

from contracts.models import Link, TextRegion
from message.errors import AnalysisError

TEXT_LIMIT = 256 * 1024
IMAGE_LIMIT = 10 * 1024 * 1024
EML_LIMIT = 2 * 1024 * 1024
PIXEL_LIMIT = 20_000_000
URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)


@dataclass
class Extraction:
    text: str = ""
    regions: list[TextRegion] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ocr_version: str | None = None
    qr_version: str | None = None


def normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def cap_text(text, warnings):
    raw = normalize(text).encode("utf-8")
    if len(raw) > TEXT_LIMIT:
        warnings.append("Extracted text was truncated at the 256 KiB limit.")
    return raw[:TEXT_LIMIT].decode("utf-8", errors="ignore")


def valid_url(value):
    if not value or len(value) > 2048 or any(c.isspace() or ord(c) < 32 for c in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port
        return bool(parts.scheme.lower() in {"http", "https"} and parts.hostname)
    except ValueError:
        return False


def links_in(text, origin, bbox=None):
    return [
        Link(url=m.group().rstrip(".,;:!?)]}"), origin=origin, bbox=bbox)
        for m in URL_RE.finditer(text)
        if valid_url(m.group().rstrip(".,;:!?)]}"))
    ]


def unique_links(links, warnings):
    result, seen = [], set()
    for link in links:
        if link.url not in seen:
            seen.add(link.url)
            result.append(link)
    if len(result) > 20:
        warnings.append("Only the first 20 distinct HTTP(S) links were retained.")
    return result[:20]


def read_artifact(root: Path, job_id, artifact_id, limit):
    """Open both path components without following symlinks, then bound the read."""
    flags = os.O_RDONLY | os.O_NOFOLLOW
    descriptors = []
    try:
        root_fd = os.open(root, flags | os.O_DIRECTORY)
        descriptors.append(root_fd)
        job_fd = os.open(job_id, flags | os.O_DIRECTORY, dir_fd=root_fd)
        descriptors.append(job_fd)
        fd = os.open(artifact_id, flags | os.O_NONBLOCK, dir_fd=job_fd)
        descriptors.append(fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise AnalysisError("INVALID_INPUT", "Artifact must be a regular file.", 422)
        if info.st_size > limit:
            raise AnalysisError("LIMIT_EXCEEDED", "File exceeds the byte limit.", 413)
        with os.fdopen(os.dup(fd), "rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise AnalysisError("LIMIT_EXCEEDED", "File exceeds the byte limit.", 413)
        return raw
    except OSError:
        raise AnalysisError("ARTIFACT_NOT_FOUND", "File unavailable.") from None
    finally:
        for fd in reversed(descriptors):
            os.close(fd)


class HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.hrefs, self.hidden = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "head"}:
            self.hidden += 1
        if self.hidden:
            return
        if tag in {"br", "p", "div", "li", "tr"}:
            self.parts.append("\n")
        if tag == "a":
            self.hrefs.extend(v for k, v in attrs if k == "href" and valid_url(v))

    def handle_endtag(self, tag):
        if tag in {"script", "style", "head"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def extract_email(raw):
    result = Extraction()
    try:
        msg = BytesParser(policy=policy.default).parsebytes(raw)
        if not msg.keys():
            raise ValueError("Missing email headers")
        plain, html = [], []

        def body_parts(part):
            if part.get_content_disposition() == "attachment" or part.get_filename():
                result.warnings.append("Email attachments were skipped by message analysis.")
                return
            if part.is_multipart():
                for child in part.iter_parts():
                    yield from body_parts(child)
            else:
                yield part

        for part in body_parts(msg):
            if part.get_content_type() == "text/plain":
                plain.append(part.get_content())
            elif part.get_content_type() == "text/html":
                parser = HTMLText()
                parser.feed(part.get_content())
                html.append("".join(parser.parts))
                result.links.extend(
                    Link(url=u, origin="email_href", bbox=None) for u in parser.hrefs
                )
        result.text = cap_text("\n".join(plain or html), result.warnings)
        result.links = links_in(result.text, "text") + result.links
        if msg.defects:
            result.warnings.append("Email parser reported malformed message structure.")
    except (ValueError, LookupError, UnicodeError, TypeError):
        raise AnalysisError("INVALID_INPUT", "Email could not be parsed.", 422) from None
    result.links = unique_links(result.links, result.warnings)
    return result


def sanitized_excerpt(text):
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[email]", text)
    text = re.sub(r"(?i)\b(password|token|secret|api[_-]?key)\s*[:=]\s*\S+", r"\1=[redacted]", text)
    text = URL_RE.sub("[URL]", text)
    return " ".join(text.split())[:240]
