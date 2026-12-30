from __future__ import annotations

import json
import os
from typing import Callable
import re
from urllib.parse import parse_qs, quote_plus, urlparse

from bs4 import BeautifulSoup
import requests

from app.downloader.http import read_response_limited, safe_get

TIMEOUT = (10, 30)
UA = "Mozilla/5.0 manga-translator-agent"


class SearchError(Exception):
    pass


def _rows(results: list[tuple[str, str, str]]) -> str:
    if not results:
        return "No results"
    return "\n\n".join(f"{i}. {title}\n{url}\n{snippet}".rstrip() for i, (title, url, snippet) in enumerate(results, 1))


RECENCY = {"day": ("day", "d"), "week": ("week", "w"), "month": ("month", "m"), "year": ("year", "y")}


MINUTES = {"day": 1440, "week": 10080, "month": 43200, "year": 525600}


def _tinyfish(query: str, count: int, key: str, recency: str = "") -> list[tuple[str, str, str]]:
    wanted = constraints(query)
    params = {"query": re.sub(r"(?<!\S)-?site:\S+", "", query).strip() or query, "num_results": count}
    if wanted["sites"]:
        params["include_domains"] = ",".join(dict.fromkeys(site.split("/")[0] for site in wanted["sites"]))
    if wanted["not_sites"]:
        params["exclude_domains"] = ",".join(dict.fromkeys(site.split("/")[0] for site in wanted["not_sites"]))
    if recency:
        params["recency_minutes"] = MINUTES[recency]
    with requests.get(
        os.environ.get("TINYFISH_SEARCH_URL") or "https://api.search.tinyfish.ai",
        params=params, timeout=TIMEOUT, allow_redirects=False,
        headers={"X-API-Key": key, "Accept": "application/json"},
    ) as reply:
        reply.raise_for_status()
        raw = read_response_limited(reply, limit_bytes=2_000_000)
    data = json.loads(raw.decode("utf-8", errors="replace"))
    return [(r.get("title") or r.get("site_name") or r["url"], r["url"], (r.get("snippet") or "")[:400])
            for r in (data.get("results") if isinstance(data, dict) else None) or [] if isinstance(r, dict) and r.get("url")]


def _tavily(query: str, count: int, key: str, recency: str = "") -> list[tuple[str, str, str]]:
    body = {"query": query, "max_results": count, **({"time_range": RECENCY[recency][0]} if recency else {})}
    with requests.post(
        "https://api.tavily.com/search", json=body, timeout=TIMEOUT, allow_redirects=False,
        headers={"Authorization": f"Bearer {key}"},
    ) as reply:
        reply.raise_for_status()
        raw = read_response_limited(reply, limit_bytes=2_000_000)
    data = json.loads(raw.decode("utf-8", errors="replace"))
    return [(r.get("title", ""), r.get("url", ""), (r.get("content") or "")[:400])
            for r in (data.get("results") if isinstance(data, dict) else None) or []]


def parse_duckduckgo(html: str, count: int) -> list[tuple[str, str, str]]:
    from bs4 import FeatureNotFound
    try:
        soup = BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        soup = BeautifulSoup(html, "html.parser")
    out = []
    for block in soup.select("div.result"):
        link = block.select_one("a.result__a")
        if link is None:
            continue
        href = link.get("href", "")
        target = parse_qs(urlparse(href).query).get("uddg", [href])[0]
        snippet = block.select_one(".result__snippet")
        out.append((link.get_text(" ", strip=True), target, snippet.get_text(" ", strip=True) if snippet else ""))
        if len(out) >= count:
            break
    return out


def _duckduckgo(query: str, count: int, recency: str = "") -> list[tuple[str, str, str]]:
    when = f"&df={RECENCY[recency][1]}" if recency else ""
    response = safe_get(f"https://html.duckduckgo.com/html/?q={quote_plus(query)}{when}", timeout=TIMEOUT, headers={"User-Agent": UA})
    try:
        html = read_response_limited(response, limit_bytes=2_000_000).decode(response.encoding or "utf-8", errors="replace")
    finally:
        response.close()
    found = parse_duckduckgo(html, count)
    if not found and ("anomaly" in html.lower() or "captcha" in html.lower()):
        raise SearchError("DuckDuckGo refused this machine; set TINYFISH_API_KEY or TAVILY_API_KEY for a search service")
    return found


def constraints(query: str) -> dict:
    found = {"sites": [], "not_sites": [], "types": [], "not_types": []}
    for sign, word, value in re.findall(r"(?<!\S)(-?)(site|filetype|ext):([^\s]+)", query, re.I):
        value = value.lower().strip("\"'")
        if word.lower() != "site":
            found["not_types" if sign else "types"].append(value.lstrip("."))
        else:
            found["not_sites" if sign else "sites"].append(re.sub(r"^https?://", "", value).rstrip("/"))
    return found


def _on_site(url: str, site: str) -> bool:
    host, _, path = site.partition("/")
    host = host.lower().removeprefix("www.")
    parts = urlparse(url)
    name = (parts.hostname or parts.netloc or "").lower().removeprefix("www.")
    return (name == host or name.endswith("." + host)) and parts.path.lstrip("/").lower().startswith(path)


def filter_results(results: list[tuple[str, str, str]], wanted: dict) -> tuple[list[tuple[str, str, str]], list[str]]:
    dropped = []
    checks = (("sites", "site:", lambda url, values: any(_on_site(url, v) for v in values)),
              ("not_sites", "-site:", lambda url, values: not any(_on_site(url, v) for v in values)),
              ("types", "filetype:", lambda url, values: any(urlparse(url).path.lower().endswith("." + v) for v in values)),
              ("not_types", "-filetype:", lambda url, values: not any(urlparse(url).path.lower().endswith("." + v) for v in values)))
    for key, label, match in checks:
        values = wanted.get(key) or []
        if not values:
            continue
        kept = [row for row in results if match(row[1], values)]
        if kept:
            results = kept
        else:
            dropped.append(f"{label}{','.join(values)}")
    return results, dropped


LABELS = {"tinyfish": "TinyFish", "tavily": "Tavily", "duckduckgo": "DuckDuckGo"}


class NotConfigured(SearchError):
    pass


def _default_providers() -> list[tuple[str, Callable]]:
    def keyed(fn: Callable, env: str) -> Callable:
        def run(query: str, count: int, recency: str = "") -> list:
            if not os.environ.get(env):
                raise NotConfigured(f"{env} is not set")
            return fn(query, count, os.environ[env], **({"recency": recency} if recency else {}))
        return run
    return [("tinyfish", keyed(_tinyfish, "TINYFISH_API_KEY")), ("tavily", keyed(_tavily, "TAVILY_API_KEY")),
            ("duckduckgo", lambda query, count, recency="": _duckduckgo(query, count, **({"recency": recency} if recency else {})))]


def search(query: str, count: int = 8, recency: str = "", providers: list[tuple[str, Callable]] | None = None) -> str:
    query = " ".join(str(query).split())[:300]
    if not query:
        raise SearchError("query is empty")
    count = max(1, min(15, int(count)))
    recency = recency if recency in RECENCY else ""
    failures, answered = [], False
    for name, run in providers or _default_providers():
        try:
            found = run(query, count, recency)
        except NotConfigured:
            continue
        except (requests.RequestException, SearchError) as exc:
            failures.append(f"{LABELS.get(name, name)}: {exc if isinstance(exc, SearchError) else type(exc).__name__}")
            continue
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}"[:200])
            continue
        if isinstance(found, str):
            if found.strip():
                return found.strip()
            answered = True
            continue
        wanted = constraints(query)
        found, dropped = filter_results(found, wanted) if found else (found, [])
        if not found:
            answered = True
            continue
        notes = "".join(f"Note: no result matched `{label}`; that constraint was not applied\n" for label in dropped)
        return notes + _rows(found)
    if answered:
        return "No results"
    raise SearchError("search failed: " + "; ".join(failures))
