"""Offline normalization shared by dataset preparation and inference."""

import re
import unicodedata
from ipaddress import ip_address
from urllib.parse import urlsplit, urlunsplit

import idna

from .schemas import MAX_URL_LENGTH

NORMALIZER_VERSION = "url-normalizer-1.0.0"
BAD_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")


def normalize_url(value):
    if len(value) > MAX_URL_LENGTH or any(
        unicodedata.category(char).startswith("C") for char in value
    ):
        raise ValueError("Invalid URL")
    value = value.strip()
    if any(char.isspace() or char == "\\" for char in value) or BAD_ESCAPE.search(value):
        raise ValueError("Invalid URL")
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname or "@" in parts.netloc:
        raise ValueError("Expected an HTTP(S) URL without credentials")
    port = parts.port
    host = parts.hostname.rstrip(".")
    if parts.netloc.endswith(":") or "%" in host:
        raise ValueError("Invalid host or port")
    if parts.netloc.startswith("["):
        if not re.fullmatch(r"\[[^\]]+\](?::[0-9]+)?", parts.netloc):
            raise ValueError("Invalid IPv6 authority")
        host = f"[{ip_address(host).compressed}]"
    else:
        host = idna.encode(host, uts46=True, std3_rules=True).decode("ascii").lower()
    authority = host if port is None else f"{host}:{port}"
    # Keep even an empty query delimiter so the lexical representation is stable.
    normalized = urlunsplit((parts.scheme, authority, parts.path, "", ""))
    if "?" in value.split("#", 1)[0]:
        normalized += "?" + parts.query
    if len(normalized) > MAX_URL_LENGTH:
        raise ValueError("Normalized URL exceeds the length limit")
    return normalized


def display_url(normalized):
    return normalized.split("?", 1)[0][:240]
