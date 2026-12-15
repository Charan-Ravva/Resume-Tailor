"""
job_scraper.py - resilient job scraping for the Streamlit resume tailor app.

Sources
  * LinkedIn   : own client for LinkedIn's public guest endpoints (pagination,
                 retries, backoff, proxy rotation, partial results, JobSpy fallback)
  * Indeed / ZipRecruiter / Glassdoor : python-jobspy, isolated per board/query/location
  * Direct ATS : DuckDuckGo site: search, strictly filtered to real job URLs on
                 Greenhouse / Lever / Ashby / Workday

Design rules
  * One failing source never hides results from the others.
  * Every run returns human-readable notes (counts, blocks, timeouts).
  * Full descriptions are fetched lazily for the one job you select
    (get_full_description) instead of hammering LinkedIn for every row.
  * No Streamlit calls inside worker threads.
"""

from __future__ import annotations

import concurrent.futures as cf
import html as htmllib
import inspect
import json
import random
import re
import threading
import time
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

try:  # Streamlit is only used to read optional secrets (PROXIES)
    import streamlit as st
except Exception:  # pragma: no cover
    st = None

try:
    from jobspy import scrape_jobs

    JOBSPY_AVAILABLE = True
except Exception:  # ImportError, or numpy/pandas ABI problems
    scrape_jobs = None
    JOBSPY_AVAILABLE = False

try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS
    except Exception:
        DDGS = None

__all__ = [
    "COLUMNS",
    "JOBSPY_AVAILABLE",
    "normalize_text",
    "parse_csv_terms",
    "parse_locations",
    "scrape_jobspy_multi",
    "search_direct_ats_expanded",
    "merge_and_deduplicate_jobs",
    "get_full_description",
]

COLUMNS = [
    "site",
    "title",
    "company",
    "location",
    "date_posted",
    "job_url",
    "description",
    "job_id",
]

LI_SEARCH = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
LI_DETAIL = "https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"
LI_MAX_START = 975  # LinkedIn stops serving results at ~1000 per search
LI_MAX_RETRIES = 4
LI_TIMEOUT = 20
LI_PREFETCH_LIMIT = 60

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
]

PLATFORM_PRIORITY = {
    "greenhouse": 1,
    "lever": 2,
    "ashby": 3,
    "workday": 4,
    "linkedin": 5,
    "indeed": 6,
    "zip_recruiter": 7,
    "glassdoor": 8,
}
ATS_PLATFORMS = {"greenhouse", "lever", "ashby", "workday"}


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def normalize_text(text):
    """Lowercase alphanumerics only, for duplicate matching."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"[^a-zA-Z0-9]", "", text.lower())


def _s(value) -> str:
    """Safe string: None / NaN / NaT -> ''."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _fmt_date(value) -> str:
    v = _s(value)
    if not v:
        return ""
    ts = pd.to_datetime(v, errors="coerce", utc=True)
    return "" if pd.isna(ts) else ts.strftime("%Y-%m-%d")


def parse_csv_terms(text, default):
    """Comma-separated list -> de-duplicated list (case-insensitive)."""
    out, seen = [], set()
    for tok in (text or "").split(","):
        tok = tok.strip()
        if tok and tok.lower() not in seen:
            seen.add(tok.lower())
            out.append(tok)
    return out or list(default)


def parse_locations(text, default):
    """
    Like parse_csv_terms, but keeps 'City, ST' together.
    'United States, New York, NY' -> ['United States', 'New York, NY'].
    A semicolon anywhere in the text switches the separator to ';'.
    """
    text = text or ""
    if ";" in text:
        parts = [p.strip() for p in text.split(";")]
    else:
        parts = []
        for tok in (p.strip() for p in text.split(",")):
            if not tok:
                continue
            if re.fullmatch(r"[A-Za-z]{2}", tok) and parts:
                parts[-1] = f"{parts[-1]}, {tok.upper()}"
            else:
                parts.append(tok)
    out, seen = [], set()
    for p in parts:
        if p and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out or list(default)


def _load_proxies():
    """Optional proxies from st.secrets['PROXIES'] (list or comma string)."""
    raw = None
    try:
        if st is not None:
            raw = st.secrets.get("PROXIES", None)
    except Exception:
        raw = None
    if not raw:
        return []
    if isinstance(raw, str):
        raw = [p.strip() for p in raw.split(",")]
    return [str(p).strip() for p in list(raw) if str(p).strip()]


def _headers():
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
    }


def _html_to_text(node) -> str:
    """Readable text from an HTML node, keeping bullets and paragraph breaks."""
    for br in node.find_all("br"):
        br.replace_with("\n")
    for li in node.find_all("li"):
        li.insert(0, "• ")
        li.append("\n")
    for blk in node.find_all(["p", "div", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6"]):
        blk.append("\n")
    text = node.get_text()
    text = re.sub(r"[ \t\r\f\v\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# LinkedIn guest client
# --------------------------------------------------------------------------
class LinkedInBlocked(Exception):
    """LinkedIn refused us (429 / 999 / login wall) after all retries."""


class LinkedInEnd(Exception):
    """No more pages (HTTP 400/404 from the paging endpoint)."""


class TimeBudgetExceeded(Exception):
    """The overall time budget for the search ran out."""


class LinkedInClient:
    def __init__(self, proxies=None, deadline=None):
        self.proxies = list(proxies or [])
        self.deadline = deadline
        self._idx = random.randrange(len(self.proxies)) if self.proxies else 0
        self.session = requests.Session()

    def _proxy_cfg(self):
        if not self.proxies:
            return None
        p = self.proxies[self._idx % len(self.proxies)]
        if "://" not in p:
            p = "http://" + p
        return {"http": p, "https": p}

    def _rotate(self):
        """Fresh cookies and (if configured) the next proxy."""
        self.session = requests.Session()
        if self.proxies:
            self._idx += 1

    def _time_left(self):
        return None if self.deadline is None else self.deadline - time.time()

    def _check_deadline(self):
        left = self._time_left()
        if left is not None and left <= 0:
            raise TimeBudgetExceeded()

    def _backoff(self, attempt, retry_after=None):
        delay = retry_after or (min(2 ** (attempt + 1), 20) + random.uniform(0, 1.5))
        delay = min(delay, 30)
        left = self._time_left()
        if left is not None:
            delay = min(delay, max(left, 0))
        time.sleep(delay)

    def get(self, url, params=None):
        reason = "no response"
        for attempt in range(LI_MAX_RETRIES):
            self._check_deadline()
            try:
                r = self.session.get(
                    url,
                    params=params,
                    headers=_headers(),
                    proxies=self._proxy_cfg(),
                    timeout=LI_TIMEOUT,
                )
            except requests.RequestException as exc:
                reason = f"network error ({type(exc).__name__})"
                self._rotate()
                self._backoff(attempt)
                continue

            final = r.url or ""
            if any(x in final for x in ("authwall", "/login", "/checkpoint")):
                reason = "LinkedIn login wall"
                self._rotate()
                self._backoff(attempt)
                continue

            sc = r.status_code
            if sc == 200:
                return r
            if sc in (400, 404):
                raise LinkedInEnd(f"HTTP {sc}")

            reason = f"HTTP {sc}"
            retry_after = None
            ra = r.headers.get("Retry-After", "")
            if ra.isdigit():
                retry_after = int(ra)
            if sc in (401, 403, 429, 999):
                self._rotate()
            self._backoff(attempt, retry_after)

        raise LinkedInBlocked(reason)


def _li_job_id(card) -> str:
    urn = card.get("data-entity-urn", "") or ""
    if not urn and card.parent is not None:
        urn = card.parent.get("data-entity-urn", "") or ""
    m = re.search(r"jobPosting:(\d+)", urn)
    if m:
        return m.group(1)
    a = card.find("a", href=True)
    if a:
        m = re.search(r"/jobs/view/(?:[^?]*?-)?(\d{6,})", a["href"])
        if m:
            return m.group(1)
    return ""


def parse_search_cards(html: str):
    """Parse LinkedIn guest search HTML into job dicts."""
    soup = BeautifulSoup(html or "", "html.parser")
    out = []
    for card in soup.select("div.base-search-card, div.base-card, div.job-search-card"):
        job_id = _li_job_id(card)
        title_el = card.select_one(".base-search-card__title")
        if not job_id or not title_el:
            continue
        company_el = card.select_one(".base-search-card__subtitle")
        loc_el = card.select_one(".job-search-card__location")
        time_el = card.find("time")
        out.append(
            {
                "site": "linkedin",
                "title": title_el.get_text(" ", strip=True),
                "company": company_el.get_text(" ", strip=True) if company_el else "",
                "location": loc_el.get_text(" ", strip=True) if loc_el else "",
                "date_posted": (time_el.get("datetime", "") if time_el else ""),
                "job_url": f"https://www.linkedin.com/jobs/view/{job_id}",
                "description": "",
                "job_id": job_id,
            }
        )
    return out


def scrape_linkedin(client, query, location, hours_old, max_results, seen_ids):
    """
    Paginate one LinkedIn search. Returns (rows, status) where status is
    'ok', 'empty', 'blocked: <why>' or 'timeout'. Partial rows are always kept.
    """
    rows, start, dry_pages = [], 0, 0
    first_page_retries = 2
    try:
        while len(rows) < max_results and start <= LI_MAX_START:
            params = {
                "keywords": query,
                "location": location,
                "start": start,
                "sortBy": "DD",
            }
            if hours_old:
                params["f_TPR"] = f"r{int(hours_old * 3600)}"

            try:
                resp = client.get(LI_SEARCH, params)
            except LinkedInEnd:
                break

            cards = parse_search_cards(resp.text)
            if not cards:
                # An empty first page can be a soft throttle: retry with fresh cookies.
                if start == 0 and first_page_retries > 0:
                    first_page_retries -= 1
                    client._rotate()
                    client._backoff(2 - first_page_retries)
                    continue
                break

            new = 0
            for c in cards:
                if c["job_id"] in seen_ids:
                    continue
                seen_ids.add(c["job_id"])
                rows.append(c)
                new += 1
                if len(rows) >= max_results:
                    break

            dry_pages = dry_pages + 1 if new == 0 else 0
            if dry_pages >= 3:
                break
            start += len(cards)
            time.sleep(random.uniform(0.8, 2.0))
    except LinkedInBlocked as exc:
        return rows, f"blocked: {exc}"
    except TimeBudgetExceeded:
        return rows, "timeout"
    return rows, ("ok" if rows else "empty")


def fetch_linkedin_description(job_id, client=None) -> str:
    client = client or LinkedInClient(proxies=_load_proxies())
    try:
        r = client.get(LI_DETAIL.format(job_id=job_id))
    except (LinkedInBlocked, LinkedInEnd, TimeBudgetExceeded):
        return ""
    soup = BeautifulSoup(r.text, "html.parser")
    node = soup.select_one("div.show-more-less-html__markup") or soup.select_one(
        "div.description__text"
    )
    return _html_to_text(node) if node else ""


# --------------------------------------------------------------------------
# JobSpy (Indeed / ZipRecruiter / Glassdoor, LinkedIn as fallback)
# --------------------------------------------------------------------------
def _jobspy_call(site, query, location, n, hours_old, proxies, fetch_desc=False):
    kwargs = {
        "site_name": [site],
        "search_term": query,
        "location": location,
        "results_wanted": n,
        "hours_old": hours_old,
        "country_indeed": "USA",
        "verbose": 0,
    }
    if proxies:
        kwargs["proxies"] = proxies
    if site == "linkedin":
        kwargs["linkedin_fetch_description"] = fetch_desc
    params = inspect.signature(scrape_jobs).parameters
    if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return scrape_jobs(**kwargs)


def standardize(df, default_site=""):
    """Force any source into COLUMNS with clean string values."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=COLUMNS)
    df = df.copy()
    if "company" not in df.columns and "company_name" in df.columns:
        df["company"] = df["company_name"]
    if "job_id" not in df.columns and "id" in df.columns:
        df["job_id"] = df["id"].astype(str).str.replace(r"^li-", "", regex=True)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    for c in ["site", "title", "company", "location", "job_url", "description", "job_id"]:
        df[c] = df[c].apply(_s)
    if default_site:
        df.loc[df["site"] == "", "site"] = default_site
    df["date_posted"] = df["date_posted"].apply(_fmt_date)
    return df[COLUMNS]


# --------------------------------------------------------------------------
# Orchestrator used by the app
# --------------------------------------------------------------------------
def _run_linkedin(queries, locations, hours_old, per_query, fetch_desc, proxies, deadline):
    notes, rows, seen = [], [], set()
    client = LinkedInClient(proxies, deadline)
    stopped = None

    for loc in locations:
        for q in queries:
            got, status = scrape_linkedin(client, q, loc, hours_old, per_query, seen)
            rows.extend(got)
            notes.append(f"LinkedIn · '{q}' in '{loc}': {len(got)} new jobs ({status})")
            if status.startswith("blocked") or status == "timeout":
                stopped = status
                break
        if stopped:
            break

    if stopped and stopped.startswith("blocked"):
        notes.append(
            "LinkedIn is blocking this IP"
            + ("" if proxies else " - add rotating proxies as PROXIES in secrets, or run the app locally")
            + f". Kept the {len(rows)} jobs fetched before the block."
        )
    elif stopped == "timeout":
        notes.append("Time budget reached before every LinkedIn search finished; partial results kept.")

    # Zero rows without a block usually means changed markup: try JobSpy's parser once.
    if not rows and not stopped and JOBSPY_AVAILABLE:
        try:
            df = _jobspy_call("linkedin", queries[0], locations[0], per_query, hours_old, proxies)
            std = standardize(df, "linkedin")
            if not std.empty:
                rows = std.to_dict("records")
                notes.append(f"LinkedIn: own parser found nothing, JobSpy fallback found {len(rows)} jobs.")
        except Exception as exc:
            notes.append(f"LinkedIn JobSpy fallback failed: {exc}")

    # Optional (slow) prefetch of descriptions for the newest jobs only.
    if fetch_desc and rows and not stopped:
        todo = [r for r in rows if r.get("job_id") and not r.get("description")][:LI_PREFETCH_LIMIT]
        halt = threading.Event()

        def work(r):
            if halt.is_set():
                return
            c = LinkedInClient(proxies, deadline)
            try:
                r["description"] = fetch_linkedin_description(r["job_id"], c)
            except Exception:
                halt.set()
            time.sleep(random.uniform(0.5, 1.2))

        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(work, todo))
        notes.append(f"LinkedIn: pre-fetched descriptions for {len(todo)} jobs.")

    return pd.DataFrame(rows, columns=COLUMNS) if rows else pd.DataFrame(columns=COLUMNS), notes


def scrape_jobspy_multi(
    queries,
    locations,
    boards,
    hours_old,
    results_per_query,
    fetch_li_desc=False,
    time_budget=240,
):
    """
    Scrape every (board x title x location) combination independently.
    Returns (DataFrame[COLUMNS], notes). Never raises for a single-source failure.
    """
    notes, frames = [], []
    deadline = time.time() + time_budget
    proxies = _load_proxies()
    if proxies:
        notes.append(f"Using {len(proxies)} proxy endpoint(s).")

    if "linkedin" in boards:
        li_df, li_notes = _run_linkedin(
            queries, locations, hours_old, results_per_query, fetch_li_desc, proxies, deadline
        )
        frames.append(li_df)
        notes.extend(li_notes)

    others = [b for b in boards if b != "linkedin"]
    if others and not JOBSPY_AVAILABLE:
        notes.append(f"{', '.join(others)} skipped: install `python-jobspy`.")
    elif others:
        tasks = [(b, q, l) for b in others for l in locations for q in queries]

        def run(task):
            b, q, l = task
            if time.time() > deadline:
                return task, None, "skipped (time budget)"
            try:
                return task, _jobspy_call(b, q, l, results_per_query, hours_old, proxies), None
            except Exception as exc:
                return task, None, f"{type(exc).__name__}: {str(exc)[:160]}"

        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            for (b, q, l), df, err in ex.map(run, tasks):
                if err:
                    notes.append(f"{b} · '{q}' in '{l}': {err}")
                else:
                    std = standardize(df, b)
                    frames.append(std)
                    notes.append(f"{b} · '{q}' in '{l}': {len(std)} jobs")

    frames = [f for f in frames if not f.empty]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return out, notes


# --------------------------------------------------------------------------
# Direct ATS search (DuckDuckGo, strictly filtered)
# --------------------------------------------------------------------------
ATS_DOMAINS = {
    "boards.greenhouse.io": ("Greenhouse", r"/jobs/\d+"),
    "job-boards.greenhouse.io": ("Greenhouse", r"/jobs/\d+"),
    "jobs.lever.co": ("Lever", r"^/[^/]+/[0-9a-fA-F-]{36}"),
    "jobs.ashbyhq.com": ("Ashby", r"^/[^/]+/[0-9a-fA-F-]{36}"),
    "myworkdayjobs.com": ("Workday", r"/job/"),
}


def _ats_platform(url):
    p = urlparse(url or "")
    host = p.netloc.lower().split(":")[0]
    for domain, (platform, pattern) in ATS_DOMAINS.items():
        if (host == domain or host.endswith("." + domain)) and re.search(pattern, p.path):
            return platform
    return None


def _company_from_url(url, platform):
    p = urlparse(url)
    if platform == "Workday":
        slug = p.netloc.split(".")[0]
    else:
        segs = [s for s in p.path.split("/") if s]
        slug = segs[0] if segs else ""
    return re.sub(r"[-_]+", " ", slug).strip().title()


def _parse_ats_title(raw, platform, url):
    raw = (raw or "").strip()
    title = company = ""
    if platform == "Greenhouse":
        m = re.match(r"^(?:Job Application for\s+)?(.+)\s+at\s+(.+)$", raw, re.I)
        if m:
            title, company = m.group(1).strip(), m.group(2).strip()
    elif platform == "Lever":
        if " - " in raw:
            company, title = [x.strip() for x in raw.split(" - ", 1)]
    elif platform == "Ashby":
        m = re.match(r"^(.+?)\s+@\s+(.+)$", raw)
        if m:
            title, company = m.group(1).strip(), m.group(2).strip()
    if not title:
        parts = [x.strip() for x in re.split(r"\s[-–|]\s", raw) if x.strip()]
        title = parts[0] if parts else raw
    if not company:
        company = _company_from_url(url, platform)
    return title, company


def _relevant(query, text):
    toks = [t for t in re.findall(r"[a-z0-9+#]+", query.lower()) if len(t) > 2]
    if not toks:
        return True
    hay = text.lower()
    hits = sum(1 for t in toks if t in hay)
    return hits >= max(1, (len(toks) + 1) // 2)


def search_direct_ats_expanded(queries, locations=None, max_per_query=20, hours_old=None, time_budget=90):
    """
    One DuckDuckGo query per (title x ATS domain). Results whose URL is not a real
    job page on an ATS domain are discarded. Location is unknown for these results
    and is left blank (DuckDuckGo cannot filter it reliably).
    """
    notes = []
    if DDGS is None:
        return pd.DataFrame(columns=COLUMNS), ["Direct portals skipped: `pip install ddgs`."]

    timelimit = None
    if hours_old:
        timelimit = "d" if hours_old <= 24 else "w" if hours_old <= 168 else "m"

    deadline = time.time() + time_budget
    rows, seen = [], set()
    per_call = max(5, min(30, int(max_per_query)))
    rate_limited = False

    try:
        with DDGS() as ddgs:
            for q in queries:
                for domain in ("boards.greenhouse.io", "job-boards.greenhouse.io",
                               "jobs.lever.co", "jobs.ashbyhq.com", "myworkdayjobs.com"):
                    if rate_limited or time.time() > deadline:
                        break
                    query = f'site:{domain} "{q}"'
                    try:
                        try:
                            results = list(ddgs.text(query, timelimit=timelimit, max_results=per_call))
                        except TypeError:
                            results = list(ddgs.text(query, max_results=per_call))
                    except Exception as exc:
                        msg = str(exc).lower()
                        if "no results" in msg:
                            continue
                        if "ratelimit" in msg or "202" in msg or "429" in msg:
                            rate_limited = True
                            notes.append("DuckDuckGo rate-limited the direct-portal search; partial results kept.")
                        else:
                            notes.append(f"Direct portals · {domain}: {str(exc)[:120]}")
                        continue

                    kept = 0
                    for item in results:
                        url = (item.get("href") or "").split("#")[0]
                        platform = _ats_platform(url)
                        if not platform or url in seen:
                            continue
                        raw_title = item.get("title", "")
                        body = item.get("body", "")
                        if not _relevant(q, f"{raw_title} {body}"):
                            continue
                        seen.add(url)
                        title, company = _parse_ats_title(raw_title, platform, url)
                        rows.append(
                            {
                                "site": platform,
                                "title": title,
                                "company": company,
                                "location": "",
                                "date_posted": "",
                                "job_url": url,
                                "description": body,
                                "job_id": "",
                            }
                        )
                        kept += 1
                    notes.append(f"Direct portals · {domain} · '{q}': {kept} job pages kept of {len(results)} hits")
                    time.sleep(random.uniform(1.0, 2.0))
    except Exception as exc:
        notes.append(f"Direct portal search failed: {exc}")

    return (pd.DataFrame(rows, columns=COLUMNS) if rows else pd.DataFrame(columns=COLUMNS)), notes


# --------------------------------------------------------------------------
# Merge / dedupe
# --------------------------------------------------------------------------
def merge_and_deduplicate_jobs(df_list):
    """
    Dedupe by company + title + city (so the same role in two cities survives),
    prefer direct-ATS links, drop job-board copies of an ATS posting, and sort
    newest first.
    """
    frames = [standardize(d) for d in df_list if isinstance(d, pd.DataFrame) and not d.empty]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    df = df[(df["title"] != "") & (df["job_url"] != "")].copy()
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)

    df["_pri"] = df["site"].map(lambda x: PLATFORM_PRIORITY.get(x.lower(), 99))
    ct = df["company"].apply(normalize_text) + "_" + df["title"].apply(normalize_text)
    city = df["location"].apply(lambda s: normalize_text(s.split(",")[0]))
    df["_ct"] = ct
    df["_key"] = ct + "_" + city

    df = df.sort_values("_pri", kind="stable")
    df = df.drop_duplicates("_key", keep="first").drop_duplicates("job_url", keep="first")

    # ATS rows have no location, so a board posting is only treated as a copy of an
    # ATS posting when the board lists that role in a single city. Multi-city roles
    # are kept so no real opening is lost.
    is_ats = df["site"].str.lower().isin(ATS_PLATFORMS)
    ats_ct = set(df.loc[is_ats, "_ct"])
    cities_per_ct = df.loc[~is_ats].assign(_city=city).groupby("_ct")["_city"].nunique()
    single_city_ct = set(cities_per_ct[cities_per_ct == 1].index)
    df = df[is_ats | ~(df["_ct"].isin(ats_ct) & df["_ct"].isin(single_city_ct))]

    df["_ts"] = pd.to_datetime(df["date_posted"], errors="coerce")
    df = df.sort_values(["_ts", "_pri"], ascending=[False, True], na_position="last", kind="stable")
    return df[COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------
# Lazy full descriptions (call when the user selects / imports one job)
# --------------------------------------------------------------------------
_DESC_CACHE = {}


def fetch_page_description(url) -> str:
    r = requests.get(url, headers=_headers(), timeout=20)
    if r.status_code != 200:
        return ""
    soup = BeautifulSoup(r.text, "html.parser")

    def find_posting(obj):
        if isinstance(obj, list):
            for o in obj:
                hit = find_posting(o)
                if hit:
                    return hit
        elif isinstance(obj, dict):
            t = obj.get("@type")
            if t == "JobPosting" or (isinstance(t, list) and "JobPosting" in t):
                return obj
            return find_posting(obj.get("@graph", []))
        return None

    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            posting = find_posting(json.loads(tag.string or ""))
        except Exception:
            continue
        if posting and posting.get("description"):
            raw = posting["description"]
            if "<" not in raw and "&lt;" in raw:
                raw = htmllib.unescape(raw)
            return _html_to_text(BeautifulSoup(raw, "html.parser"))

    for sel in ("#content", "#app_body", ".posting-page", "main", "article"):
        node = soup.select_one(sel)
        if node:
            return _html_to_text(node)[:12000]
    return ""


def _id_from_url(url):
    m = re.search(r"/jobs/view/(?:[^?]*?-)?(\d{6,})", url or "")
    return m.group(1) if m else ""


def get_full_description(row) -> str:
    """Best available description for one result row (dict or pandas Series)."""
    get = row.get if hasattr(row, "get") else (lambda k, d="": d)
    desc = _s(get("description", ""))
    site = _s(get("site", "")).lower()
    url = _s(get("job_url", ""))
    job_id = _s(get("job_id", "")) or _id_from_url(url)
    key = (site, job_id or url)
    if key in _DESC_CACHE:
        return _DESC_CACHE[key]

    full = ""
    try:
        if site == "linkedin" and len(desc) < 500 and job_id:
            full = fetch_linkedin_description(job_id)
        elif site in ATS_PLATFORMS and url:
            full = fetch_page_description(url)
    except Exception:
        full = ""

    if len(full) > len(desc):
        _DESC_CACHE[key] = full
        return full
    return desc