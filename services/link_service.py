import asyncio
import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx

_TRAILING = ".,;:)]}'\""


def squash(s: str) -> str:
    """Remove all whitespace, so a link broken over two lines still matches."""
    return re.sub(r"\s+", "", s)


def appears_in(link_text: str, haystack_squashed: str) -> bool:
    """The no-invention check: the link must exist, character for character, in the paper
    (case-sensitive, because URL paths are)."""
    t = squash(link_text).rstrip(_TRAILING)
    return len(t) >= 4 and t in haystack_squashed


def to_url(link_text: str) -> str | None:
    """Turn what the paper printed into something clickable. Only adds a scheme or doi.org;
    never changes the text. Returns None for identifiers with no URL (e.g. an accession number)."""
    t = squash(link_text).rstrip(_TRAILING)
    t = re.sub(r"^doi:", "", t, flags=re.I)
    if re.match(r"^https?://", t, re.I):
        return t
    if re.match(r"^10\.\d{4,9}/", t):
        return "https://doi.org/" + t
    if re.match(r"^(www\.)?[\w-]+(\.[\w-]+)+/", t):          # bare 'github.com/user/repo'
        return "https://" + t
    return None


def split_windows(text: str, size: int = 70000, overlap: int = 2000) -> list[str]:
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return out


# ── Checking that links work (with SSRF protection) ───────────────────────────
# URLs come from uploaded PDFs (untrusted). Never fetch anything that resolves to a private,
# loopback or link-local address, and re-check on every redirect hop.

async def _is_public_url(url: str) -> bool:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo, p.hostname, p.port or (443 if p.scheme == "https" else 80)
        )
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if (ip.is_private or ip.is_loopback or ip.is_link_local
                    or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
                return False
    except (OSError, ValueError):
        return False
    return True


async def _check_url(client: httpx.AsyncClient, url: str, max_hops: int = 3) -> tuple[str, int | None]:
    current = url
    for _ in range(max_hops + 1):
        if not await _is_public_url(current):
            return "not_checked", None
        try:
            async with client.stream("GET", current) as r:       # status only; body never read
                code = r.status_code
                location = r.headers.get("location")
        except httpx.HTTPError:
            return "unreachable", None
        if code in (301, 302, 303, 307, 308) and location:
            current = urljoin(current, location)
            continue
        if 200 <= code < 300:
            return "reachable", code
        if code in (401, 403):
            return "restricted_or_blocked", code
        if code in (404, 410):
            return "not_found", code
        return "unreachable", code
    return "unreachable", None


async def verify_links(links: list[dict]) -> list[dict]:
    """Fills `status` and `http_status` on each dict that has a 'url' (in place)."""
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(
        timeout=8,
        follow_redirects=False,
        headers={"User-Agent": "Mozilla/5.0 (academic-research-assistant link checker)"},
    ) as client:
        async def check(link: dict):
            async with sem:
                link["status"], link["http_status"] = await _check_url(client, link["url"])

        await asyncio.gather(*[check(l) for l in links])
    return links

def norm(s: str) -> str:
    """Lowercase letters and digits only. Used to check that a title or quote really exists in the
    paper, regardless of spacing, hyphenation at line breaks, quote style or case."""
    return re.sub(r"[^0-9a-z]", "", s.lower())


def appears_norm(text: str, haystack_norm: str) -> bool:
    t = norm(text)
    return len(t) >= 4 and t in haystack_norm


def expand_numeric_markers(markers: list[str]) -> set[str]:
    """'[12]', '[12, 15]', '[12-14]' -> {'12','13','14','15'}"""
    nums: set[str] = set()
    for m in markers:
        for a, b in re.findall(r"(\d+)\s*[–—-]\s*(\d+)", m):
            if 0 <= int(b) - int(a) <= 50:
                nums.update(str(n) for n in range(int(a), int(b) + 1))
        nums.update(re.findall(r"\d+", m))
    return nums