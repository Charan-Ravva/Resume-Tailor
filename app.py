"""
AI Resume Tailor & Job Tracker - single file.
Run with:  streamlit run app.py
"""

import concurrent.futures as cf
import html as htmllib
import inspect
import io
import json
import random
import re
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import altair as alt
import pandas as pd
import PyPDF2
import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from supabase import Client, create_client
from xhtml2pdf import pisa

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

st.set_page_config(page_title="AI Resume Tailor & Job Tracker", layout="wide")

# --- CONSTANTS ---
LOCAL_TZ = "America/New_York"
STATUSES = ["Tailored", "Applied", "Interviewing", "Offer", "Rejected"]
APPLIED_STATUSES = ["Applied", "Interviewing", "Offer", "Rejected"]

# --- CONFIGURATION ---
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY)

SUPABASE_URL = st.secrets.get("SUPABASE_URL", "")
SUPABASE_KEY = st.secrets.get("SUPABASE_KEY", "")


@st.cache_resource
def get_supabase_client() -> Client:
    """Initializes and caches the Supabase client connection."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        return None
    return create_client(SUPABASE_URL, SUPABASE_KEY)


supabase_client = get_supabase_client()


# --- SUPABASE DATABASE & STORAGE HELPERS ---
def save_application_supabase(
    job_id, company, title, location, job_url, ats_score, status, notes, pdf_bytes
):
    """Saves application record to Supabase Postgres and uploads PDF to Storage."""
    if not supabase_client:
        return False

    pdf_filename = f"{job_id}.pdf"

    try:
        supabase_client.storage.from_("resumes").upload(
            path=pdf_filename,
            file=pdf_bytes,
            file_options={"content-type": "application/pdf", "upsert": "true"},
        )
    except Exception as e:
        st.warning(f"Note on PDF Storage upload: {e}")

    data = {
        "job_id": job_id,
        "company": company,
        "title": title,
        "location": location,
        "job_url": job_url,
        "ats_score": str(ats_score),
        "status": status,
        "notes": notes,
        "pdf_path": pdf_filename,
    }
    supabase_client.table("applications").upsert(data).execute()
    return True


def fetch_all_applications_supabase():
    """Fetches all applications from Supabase ordered by date created."""
    if not supabase_client:
        return pd.DataFrame()
    res = (
        supabase_client.table("applications")
        .select("*")
        .order("created_at", desc=True)
        .execute()
    )
    return pd.DataFrame(res.data) if res.data else pd.DataFrame()


def download_pdf_from_supabase(pdf_filename):
    """Retrieves PDF binary from Supabase Storage."""
    if not supabase_client or not pdf_filename:
        return None
    try:
        return supabase_client.storage.from_("resumes").download(pdf_filename)
    except Exception as e:
        st.error(f"Error fetching PDF from storage: {e}")
        return None


def update_application_status_supabase(job_id, status, notes=None):
    """Updates status (and optionally notes). Stamps applied_at the first time
    a job moves into an applied status."""
    if not supabase_client:
        return
    payload = {"status": status}
    if notes is not None:
        payload["notes"] = notes
    if status in APPLIED_STATUSES:
        cur = (
            supabase_client.table("applications")
            .select("applied_at")
            .eq("job_id", job_id)
            .execute()
        )
        if cur.data and not cur.data[0].get("applied_at"):
            payload["applied_at"] = datetime.now(timezone.utc).isoformat()
    supabase_client.table("applications").update(payload).eq("job_id", job_id).execute()


def delete_application_supabase(job_id, pdf_filename):
    """Deletes an application record and its PDF from Supabase."""
    if not supabase_client:
        return
    supabase_client.table("applications").delete().eq("job_id", job_id).execute()
    if pdf_filename:
        try:
            supabase_client.storage.from_("resumes").remove([pdf_filename])
        except Exception:
            pass


# ==========================================================================
# JOB SCRAPER ENGINE
# ==========================================================================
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


# ==========================================================================
# DASHBOARD DATA PREP
# ==========================================================================
def prepare_dashboard_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Adds tz-aware timestamps, naive day columns and a numeric ATS score."""
    df = raw_df.copy()

    for col in ("applied_at", "notes", "job_url", "pdf_path", "ats_score"):
        if col not in df.columns:
            df[col] = None

    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="ISO8601").dt.tz_convert(LOCAL_TZ)
    df["applied_at"] = pd.to_datetime(df["applied_at"], utc=True, errors="coerce", format="ISO8601").dt.tz_convert(LOCAL_TZ)

    # pandas 3 keeps datetime resolutions (s/ms/us/ns) and refuses to mix them,
    # so force both columns to the same unit before combining.
    df["created_at"] = df["created_at"].dt.as_unit("ns")
    df["applied_at"] = df["applied_at"].dt.as_unit("ns")

    # Older rows marked Applied before applied_at existed: fall back to created_at.
    mask = df["status"].isin(APPLIED_STATUSES) & df["applied_at"].isna()
    df["applied_at"] = df["applied_at"].where(~mask, df["created_at"])

    df["created_day"] = df["created_at"].dt.tz_localize(None).dt.normalize()
    df["applied_day"] = df["applied_at"].dt.tz_localize(None).dt.normalize()
    df["ats_num"] = pd.to_numeric(df["ats_score"].astype(str).str.rstrip("%"), errors="coerce")
    df["company"] = df["company"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").astype(str)
    return df


# --- SESSION STATE INITIALIZATION ---
for _key, _default in {
    "selected_jd": "",
    "selected_company": "",
    "selected_title": "",
    "selected_location": "",
    "selected_job_url": "",
    "search_debug": "",
    "scraper_notes": [],
}.items():
    if _key not in st.session_state:
        st.session_state[_key] = _default


# --- RESUME TAILOR HELPERS ---
def extract_text_from_pdf(uploaded_file):
    """Extracts raw text from uploaded PDF resume."""
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted
    return text


def tailor_resume(resume_text, job_description):
    """Sends prompt to Gemini and enforces rigid JSON schema response."""
    prompt = f"""
    You are an expert technical recruiter.
    Analyze this candidate's resume:
    {resume_text}

    Optimize it against this Job Description:
    {job_description}

    CANDIDATE INFO:
    - Name: Sri Charan Ravva
    - Email: Sricharan.ravva07@gmail.com
    - Phone: 616-439-0213
    - Location: New York, USA
    - LinkedIn: www.linkedin.com/in/charanravva

    STEP 1: TARGET FOCUS IDENTIFICATION
    Identify the 3 to 5 core themes or highest-priority keywords emphasized most in the JD.

    STEP 2: MANDATORY BULLET RESTRUCTURING & REWRITING (STRICT)
    For EACH position in professional_experience:
    1. REORDER: Move or add bullet points that directly match the JD at the start. Generate 9 high-impact bullets for both roles.
    2. WRITE NEW BULLETS: Generate 1 to 2 BRAND NEW bullet points explicitly describing accomplishment-driven tasks built around missing JD keywords.
    3. NO TACKING ON / REWRITE ENTIRELY: Rewrite the entire sentence seamlessly around the accomplishment.
    4. STRUCTURE RULE: Every single bullet point MUST strictly follow:
       [Strong Action Verb] + [Context & Business Task] + [Technical Tool Used] + [Quantifiable Business Outcome/Metric].

    STEP 3:
    - DO NOT alter past or current employment job titles inside professional_experience. Only reflect the target position title inside the Professional Summary.

    STEP 4: KEYWORD GAP AUDIT & FULL BASE SKILL PRESERVATION
- PRESERVE ALL BASE SKILLS: Keep EVERY category, tool, platform, language, and methodology already present in the candidate's base resume. Do NOT drop, omit, or summarize away any existing skill from the base resume, even if it is not mentioned in the JD.
- ADD MISSING JD SKILLS: Scan the JD against the base resume across:
  - Platforms & Tools
  - Languages & Scripting
  - Methodologies & Processes
      Add missing JD-relevant tools/skills into the matching category in "technical_skills" without deleting existing skills from the base resume.
- REORDER WITHIN CATEGORY: Within each category, place skills/tools mentioned in the JD FIRST, followed by the remaining skills from the base resume.
    
    STEP 5: PROFESSIONAL SUMMARY CUSTOMIZATION
    Rewrite summary (4–5 sentences max) to directly reflect target role title and core responsibilities. Strip out ALL LaTeX symbols.

    Output a single JSON object matching this schema:
    {{
      "name": "Sri Charan Ravva",
      "contact": {{ "email": "...", "phone": "...", "location": "...", "linkedin": "..." }},
      "summary": "Optimized professional summary paragraph",
      "technical_skills": {{
         "Category Name": ["Skill 1", "Skill 2"]
      }},
      "professional_experience": [
         {{
           "company": "...",
           "role": "...",
           "date": "...",
           "location": "...",
           "bullets": ["Optimized bullet 1", "Optimized bullet 2"]
         }}
      ],
      "education": [
         {{ "degree": "...", "school": "...", "date": "..." }}
      ],
      "estimated_ats_score": "95%",
      "added_keywords": ["keyword1"],
      "missing_keywords": ["keyword2"],
      "explanation": "Brief explanation of updates."
    }}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json", temperature=0.0
        ),
    )

    if not response.text:
        raise ValueError(
            "Gemini returned an empty response. Try again or shorten the job description."
        )

    raw = response.text.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


def create_pdf(data):
    """Compiles JSON data structure into formatted PDF file."""
    linkedin_raw = str(data.get("contact", {}).get("linkedin", "")).strip()
    if "linkedin.com/" not in linkedin_raw.lower():
        linkedin_raw = "www.linkedin.com/in/charanravva"
    linkedin_url = (
      linkedin_raw if linkedin_raw.startswith("http") else f"https://{linkedin_raw}"
  )
    linkedin_html = f'<a href="{linkedin_url}">{linkedin_raw}</a>'

    skills_html = ""
    for category, skills in data.get("technical_skills", {}).items():
        skills_html += f"""
        <p style="margin: 2px 0; font-size: 10pt;">
            <strong>{category}:</strong> {", ".join(skills)}
        </p>
        """

    experience_html = ""
    for job in data.get("professional_experience", []):
        bullets_html = "".join(
            [
                f"<li style='margin-bottom: 2px; font-size: 9.5pt;'>{b}</li>"
                for b in job.get("bullets", [])
            ]
        )
        experience_html += f"""
        <div class="job-block">
            <table style="width: 100%; margin-top: 4px; margin-bottom: 2px;" cellpadding="0" cellspacing="0">
                <tr style="-pdf-keep-with-next: true;">
                    <td style="font-weight: bold; font-size: 10pt; width: 60%;">{job.get('role')}, {job.get('company')}</td>
                    <td style="text-align: right; font-style: italic; font-size: 10pt; width: 40%;">{job.get('date')} | {job.get('location')}</td>
                </tr>
            </table>
            <ul style="margin-top: 2px; margin-bottom: 6px; padding-left: 18px;">
                {bullets_html}
            </ul>
        </div>
        """

    education_html = ""
    for edu in data.get("education", []):
        education_html += f"""
        <div style="page-break-inside: avoid;">
            <table style="width: 100%; margin-top: 4px;" cellpadding="0" cellspacing="0">
                <tr>
                    <td style="font-weight: bold; font-size: 10pt; width: 70%;">{edu.get('degree')}</td>
                    <td style="text-align: right; font-style: italic; font-size: 10pt; width: 30%;">{edu.get('date')}</td>
                </tr>
                <tr>
                    <td style="font-size: 10pt; font-style: italic;" colspan="2">{edu.get('school')}</td>
                </tr>
            </table>
        </div>
        """

    html_template = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        @page {{ size: letter; margin: 0.4in; }}
        body {{ font-family: calibri; color: #111111; text-align: justify; line-height: 1.25; font-size: 9pt; }}
        .name {{ text-align: center; font-size: 16pt; font-weight: bold; margin-bottom: 2px; }}
        .contact {{ text-align: center; font-size: 9.5pt; margin-bottom: 10px; color: #111111; }}
        .contact a {{ color: #0066CC; text-decoration: underline; }}
        .section-title {{
            font-size: 11pt; font-weight: bold; text-transform: uppercase;
            border-bottom: 1px solid #222222; margin-top: 8px; margin-bottom: 4px;
            padding-bottom: 1px; page-break-after: avoid; -pdf-keep-with-next: true;
        }}
        .summary {{ font-size: 9.5pt; text-align: justify; margin-bottom: 6px; }}
        .job-block {{margin-bottom: 6px; }}
    </style>
    </head>
    <body>
        <div class="name">{data.get('name', 'Sri Charan Ravva')}</div>
        <div class="contact">
            {data['contact'].get('email', '')} | {data['contact'].get('phone', '')} | {data['contact'].get('location', '')} | {linkedin_html}
        </div>
        <div class="section-title">Summary</div>
        <div class="summary">{data.get('summary', '')}</div>
        <div class="section-title">Technical Skills</div>
        {skills_html}
        <div class="section-title">Professional Experience</div>
        {experience_html}
        <div class="section-title">Education</div>
        {education_html}
    </body>
    </html>
    """

    result = io.BytesIO()
    pisa_status = pisa.CreatePDF(html_template, dest=result)
    if not pisa_status.err:
        result.seek(0)
        return result
    return None


# --- STREAMLIT UI ---
tab1, tab2, tab3 = st.tabs(
    ["🔍 Job Scraper", "🎯 Resume Tailor", "📊 Application Tracker Dashboard"]
)

# ==========================================
# TAB 1: LIVE JOB SCRAPER
# ==========================================
with tab1:
    st.header("Find Job Postings")

    timeframe_map = {
        "Last 24 Hours": 24,
        "Last 3 Days": 72,
        "Last 1 Week": 168,
        "Last 1 Month": 720,
    }

    col_a, col_b, col_c, col_d = st.columns([2.2, 1.6, 1.2, 1])
    with col_a:
        queries_input = st.text_input(
            "Job Titles (comma-separated)",
            value="Marketing Analyst, Marketing Data Analyst, Business Intelligence Analyst",
        )
    with col_b:
        locations_input = st.text_input(
            "Locations (comma-separated)",
            value="United States, New York, NY",
            help="'City, ST' stays together. Use ';' between locations to be explicit.",
        )
    with col_c:
        selected_timeframe = st.selectbox(
            "Date Posted", options=list(timeframe_map.keys()), index=2
        )
    with col_d:
        results_num = st.number_input("Max Results", min_value=10, max_value=100, value=25)

    col_s1, col_s2, col_s3 = st.columns([2.5, 1.3, 1.2])
    with col_s1:
        boards = st.multiselect(
            "Target Platforms",
            ["linkedin", "indeed", "zip_recruiter", "glassdoor"],
            default=["linkedin", "indeed"],
        )
    with col_s2:
        include_direct_ats = st.checkbox(
            "Include Direct Portals (Greenhouse, Lever)", value=True
        )
    with col_s3:
        hide_tracked = st.checkbox("Hide Tracked", value=True)

    fetch_li_desc = st.checkbox(
        "Pre-fetch LinkedIn descriptions (newest 60, slower)",
        value=False,
        help=(
            "Not needed: the full description is fetched automatically when you"
            " import a job. Turning this on makes the search slower and more"
            " likely to be rate-limited."
        ),
    )

    if st.button("Search Fresh Postings", type="primary"):
        st.session_state.pop("jobs_df", None)
        st.session_state.search_debug = ""
        st.session_state.scraper_notes = []

        queries = parse_csv_terms(queries_input, ["Marketing Analyst"])
        locations = parse_locations(locations_input, ["United States"])
        selected_hours = timeframe_map[selected_timeframe]
        debug_lines, all_notes = [], []

        with st.spinner(
            f"Searching {len(queries)} title(s) across {len(locations)} location(s)..."
        ):
            try:
                df_jobspy, js_notes = scrape_jobspy_multi(
                    queries=queries,
                    locations=locations,
                    boards=boards,
                    hours_old=selected_hours,
                    results_per_query=int(results_num),
                    fetch_li_desc=fetch_li_desc,
                )
                all_notes.extend(js_notes)
                debug_lines.append(f"Job boards raw results: {len(df_jobspy)}")

                df_ats = pd.DataFrame(columns=COLUMNS)
                if include_direct_ats:
                    df_ats, ats_notes = search_direct_ats_expanded(
                        queries=queries,
                        locations=locations,
                        max_per_query=int(results_num),
                        hours_old=selected_hours,
                    )
                    all_notes.extend(ats_notes)
                debug_lines.append(f"Direct ATS raw results: {len(df_ats)}")

                final_jobs_df = merge_and_deduplicate_jobs([df_ats, df_jobspy])
                debug_lines.append(f"After dedupe: {len(final_jobs_df)}")

                if hide_tracked and not final_jobs_df.empty:
                    tracked_apps = fetch_all_applications_supabase()
                    if not tracked_apps.empty:
                        tracked_keys = set(
                            tracked_apps["company"].apply(normalize_text)
                            + "_"
                            + tracked_apps["title"].apply(normalize_text)
                        )
                        check_key = (
                            final_jobs_df["company"].apply(normalize_text)
                            + "_"
                            + final_jobs_df["title"].apply(normalize_text)
                        )
                        final_jobs_df = final_jobs_df[~check_key.isin(tracked_keys)]
                        debug_lines.append(
                            f"After removing already-tracked: {len(final_jobs_df)}"
                        )

                if not final_jobs_df.empty:
                    st.session_state.jobs_df = final_jobs_df.reset_index(drop=True)
                    st.success(f"Found {len(final_jobs_df)} fresh, un-tracked jobs!")
                else:
                    st.warning(
                        "No new untracked jobs found matching your criteria"
                        f" within the {selected_timeframe.lower()}. Check the"
                        " warnings below for per-source details."
                    )
            except Exception as err:
                debug_lines.append(f"Scraper error: {err}")
                st.error(f"Error executing scraper: {err}")

        st.session_state.search_debug = " · ".join(debug_lines)
        st.session_state.scraper_notes = all_notes

    if st.session_state.search_debug:
        st.caption(f"🛠️ {st.session_state.search_debug}")

    if st.session_state.scraper_notes:
        with st.expander("⚠️ Scraper Report (per-source counts, blocks, warnings)"):
            for note in st.session_state.scraper_notes:
                st.write(f"- {note}")

    if "jobs_df" in st.session_state and not st.session_state.jobs_df.empty:
        df = st.session_state.jobs_df

        st.caption(
            "💡 **Tip:** Click the **Apply ↗️** link to view the job, or click"
            " anywhere on a row to select and import it."
        )

        event = st.dataframe(
            df[["site", "title", "company", "location", "date_posted", "job_url"]],
            column_config={
                "job_url": st.column_config.LinkColumn(
                    "Apply", display_text="Apply ↗️", help="Click to open application page"
                ),
                "site": st.column_config.TextColumn("Platform"),
                "title": st.column_config.TextColumn("Job Title"),
                "company": st.column_config.TextColumn("Company"),
                "location": st.column_config.TextColumn("Location"),
                "date_posted": st.column_config.TextColumn("Posted"),
            },
            on_select="rerun",
            selection_mode="single-row",
            use_container_width=True,
            hide_index=True,
        )

        selected_rows = event.selection.get("rows", [])

        if selected_rows:
            selected_row = df.iloc[selected_rows[0]]

            st.markdown("---")
            st.markdown(
                f"### Selected: **{selected_row['title']}** at **{selected_row['company']}**"
            )

            col_act1, col_act2 = st.columns([1, 2])
            with col_act1:
                st.link_button(
                    "🔗 Open Job Page", selected_row["job_url"], use_container_width=True
                )
            with col_act2:
                if st.button(
                    "➡️ Import Description into Resume Tailor",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("Fetching full job description..."):
                        full_desc = get_full_description(selected_row)
                    st.session_state.selected_jd = full_desc
                    st.session_state.selected_company = selected_row.get("company", "")
                    st.session_state.selected_title = selected_row.get("title", "")
                    st.session_state.selected_location = selected_row.get("location", "")
                    st.session_state.selected_job_url = selected_row.get("job_url", "")
                    if len(full_desc) < 300:
                        st.warning(
                            "Only a short description could be fetched. Open the job"
                            " page and paste the full text in the Resume Tailor tab."
                        )
                    st.toast("Job imported! Switch to the Resume Tailor tab.", icon="🎯")

            with st.expander("Preview Full Job Description"):
                with st.spinner("Loading description..."):
                    preview = get_full_description(selected_row)
                st.write(preview or "No description available.")
        else:
            st.info("👆 Click on any job row above to select it for auto-fill.")


# ==========================================
# TAB 2: RESUME TAILOR
# ==========================================
with tab2:
    st.header("🎯 AI Resume Tailor")
    st.write(
        "Upload a base resume, review or edit the target job description, and"
        " generate your optimized PDF."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Your Master Resume")
        uploaded_resume = st.file_uploader("Upload PDF", type=["pdf"])

    with col2:
        st.subheader("2. Target Job Details")
        company_name = st.text_input(
            "Company Name",
            value=st.session_state.selected_company,
            placeholder="e.g., Intuit, Google, PepsiCo",
        )
        job_description = st.text_area(
            "Paste Job Description Here",
            value=st.session_state.selected_jd,
            height=200,
        )

    if st.button("Tailor My Resume", type="primary", use_container_width=True):
        if uploaded_resume and job_description:
            with st.spinner("Analyzing data and generating your optimized resume document..."):
                try:
                    base_text = extract_text_from_pdf(uploaded_resume)
                    result_data = tailor_resume(base_text, job_description)
                    pdf_buffer = create_pdf(result_data)

                    if pdf_buffer:
                        st.success("Resume Tailored and Formatted Successfully!")
                        st.metric(
                            label="Estimated ATS Match Score",
                            value=result_data.get("estimated_ats_score", "N/A"),
                        )
                        st.info(f"**Optimization Summary:** {result_data.get('explanation', '')}")

                        colA, colB = st.columns(2)
                        with colA:
                            with st.expander("✅ Keywords Integrated"):
                                st.write(", ".join(result_data.get("added_keywords", [])))
                        with colB:
                            with st.expander("❌ Omitted Keywords"):
                                st.write(", ".join(result_data.get("missing_keywords", [])))

                        clean_company = (
                            re.sub(r"[^a-zA-Z0-9]", "_", company_name.strip().lower())
                            if company_name
                            else "company"
                        )
                        clean_company = re.sub(r"_+", "_", clean_company).strip("_")
                        download_filename = f"Sri_charan_ravva_{clean_company}.pdf"

                        stored_title = st.session_state.get("selected_title") or "Target Role"
                        job_id = f"{clean_company}_{re.sub(r'[^a-zA-Z0-9]', '_', stored_title.lower())}"

                        save_success = save_application_supabase(
                            job_id=job_id,
                            company=company_name or "Target Company",
                            title=stored_title,
                            location=st.session_state.get("selected_location", "USA"),
                            job_url=st.session_state.get("selected_job_url", ""),
                            ats_score=result_data.get("estimated_ats_score", "N/A"),
                            status="Tailored",
                            notes=result_data.get("explanation", ""),
                            pdf_bytes=pdf_buffer.getvalue(),
                        )
                        if save_success:
                            st.toast("Saved application record and PDF to Supabase!", icon="☁️")

                        st.download_button(
                            label="⬇️ Download Optimized Resume (.pdf)",
                            data=pdf_buffer,
                            file_name=download_filename,
                            mime="application/pdf",
                            type="primary",
                        )
                    else:
                        st.error(
                            "The PDF rendering engine encountered a layout error"
                            " processing the generated text."
                        )
                except Exception as e:
                    st.error(f"An error occurred during runtime processing: {e}")
        else:
            st.warning(
                "Please make sure you have uploaded a resume file and provided a"
                " target job description."
            )


# ==========================================
# TAB 3: APPLICATION TRACKER DASHBOARD
# ==========================================
with tab3:
    st.header("📊 Application Tracker Dashboard")

    raw_df = fetch_all_applications_supabase()

    if raw_df.empty:
        st.info("No applications tracked yet. Tailor a resume to populate this tracker!")
    else:
        apps_df = prepare_dashboard_df(raw_df)

        now = pd.Timestamp.now(tz=LOCAL_TZ)
        today = pd.Timestamp(now.date())
        yesterday = today - pd.Timedelta(days=1)

        applied_df = apps_df[apps_df["status"].isin(APPLIED_STATUSES)]

        def count_between(series, start, end):
            return int(((series >= start) & (series <= end)).sum())

        applied_today = count_between(applied_df["applied_day"], today, today)
        applied_yday = count_between(applied_df["applied_day"], yesterday, yesterday)
        last7 = count_between(applied_df["applied_day"], today - pd.Timedelta(days=6), today)
        prev7 = count_between(
            applied_df["applied_day"],
            today - pd.Timedelta(days=13),
            today - pd.Timedelta(days=7),
        )

        days_with_apps = set(applied_df["applied_day"].dropna())
        cursor = today if today in days_with_apps else yesterday
        streak = 0
        while cursor in days_with_apps:
            streak += 1
            cursor -= pd.Timedelta(days=1)

        st.subheader(f"🔥 Today · {now.strftime('%A, %b %d')}")
        t1, t2, t3, t4 = st.columns([1.2, 1.2, 1.2, 1.6])
        with t4:
            daily_goal = st.number_input(
                "Daily goal", min_value=1, max_value=200, value=10, key="daily_goal"
            )
        t1.metric(
            "Applied Today",
            applied_today,
            delta=applied_today - applied_yday,
            help="Delta compares to yesterday",
        )
        t2.metric(
            "Last 7 Days",
            last7,
            delta=last7 - prev7,
            help="Delta compares to the previous 7 days",
        )
        t3.metric("Streak 🔥", f"{streak} day{'s' if streak != 1 else ''}")
        st.progress(
            min(applied_today / daily_goal, 1.0),
            text=(
                f"{applied_today} / {daily_goal} applications today"
                + (" 🎉 Goal hit!" if applied_today >= daily_goal else "")
            ),
        )

        st.divider()

        total = len(apps_df)
        n_applied = len(applied_df)
        n_interview = int(apps_df["status"].isin(["Interviewing", "Offer"]).sum())
        n_offer = int((apps_df["status"] == "Offer").sum())
        n_backlog = int((apps_df["status"] == "Tailored").sum())
        avg_ats = apps_df["ats_num"].mean()

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Total Tracked", total)
        k2.metric("To Apply 📥", n_backlog, help="Tailored but not yet applied")
        k3.metric("Applied", n_applied)
        k4.metric(
            "Interview Rate",
            f"{n_interview / n_applied * 100:.1f}%" if n_applied else "—",
            help="Interviewing + Offer, divided by all applied",
        )
        k5.metric("Offers 🍾", n_offer)
        k6.metric("Avg ATS Match", f"{avg_ats:.1f}%" if pd.notna(avg_ats) else "N/A")

        st.divider()

        range_choice = st.radio(
            "Chart range",
            ["7 days", "14 days", "30 days", "90 days", "All time"],
            index=2,
            horizontal=True,
        )
        if range_choice == "All time":
            start_day = apps_df["created_day"].min()
        else:
            start_day = today - pd.Timedelta(days=int(range_choice.split()[0]) - 1)
        all_days = pd.date_range(start_day, today, freq="D")

        tailored_daily = apps_df.groupby("created_day").size().reindex(all_days, fill_value=0)
        applied_daily = applied_df.groupby("applied_day").size().reindex(all_days, fill_value=0)

        daily_long = pd.DataFrame(
            {
                "Day": list(all_days) * 2,
                "Type": ["Tailored"] * len(all_days) + ["Applied"] * len(all_days),
                "Count": list(tailored_daily.values) + list(applied_daily.values),
            }
        )

        cA, cB = st.columns(2)
        with cA:
            st.markdown("##### 📅 Daily Activity")
            daily_chart = (
                alt.Chart(daily_long)
                .mark_bar()
                .encode(
                    x=alt.X("Day:T", title=None, axis=alt.Axis(format="%b %d")),
                    y=alt.Y("Count:Q", title=None),
                    color=alt.Color("Type:N", legend=alt.Legend(orient="top")),
                    xOffset="Type:N",
                    tooltip=["Day:T", "Type:N", "Count:Q"],
                )
                .properties(height=280)
            )
            st.altair_chart(daily_chart, use_container_width=True)

        with cB:
            st.markdown("##### 📈 Cumulative Applications")
            if applied_df.empty:
                st.caption("No applications marked as Applied yet.")
            else:
                cum_range = pd.date_range(applied_df["applied_day"].min(), today, freq="D")
                cumulative = (
                    applied_df.groupby("applied_day")
                    .size()
                    .reindex(cum_range, fill_value=0)
                    .cumsum()
                )
                cum_df = pd.DataFrame(
                    {"Day": cumulative.index, "Total Applied": cumulative.values}
                )
                cum_chart = (
                    alt.Chart(cum_df)
                    .mark_area(line=True, opacity=0.25)
                    .encode(
                        x=alt.X("Day:T", title=None, axis=alt.Axis(format="%b %d")),
                        y=alt.Y("Total Applied:Q", title=None),
                        tooltip=["Day:T", "Total Applied:Q"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(cum_chart, use_container_width=True)

        cC, cD, cE = st.columns([1.2, 1, 1])
        with cC:
            st.markdown("##### 🪜 Pipeline Funnel")
            for label, val in [
                ("Tracked", total),
                ("Applied", n_applied),
                ("Interviewing / Offer", n_interview),
                ("Offer", n_offer),
            ]:
                st.progress(val / total if total else 0, text=f"{label}: {val}")

        with cD:
            st.markdown("##### 🏷️ Status Breakdown")
            status_counts = (
                apps_df["status"]
                .value_counts()
                .reindex(STATUSES, fill_value=0)
                .rename_axis("Status")
                .reset_index(name="Count")
            )
            status_chart = (
                alt.Chart(status_counts)
                .mark_bar()
                .encode(
                    x=alt.X("Status:N", sort=STATUSES, title=None),
                    y=alt.Y("Count:Q", title=None),
                    color=alt.Color("Status:N", legend=None, sort=STATUSES),
                    tooltip=["Status", "Count"],
                )
                .properties(height=220)
            )
            st.altair_chart(status_chart, use_container_width=True)

        with cE:
            st.markdown("##### 🏢 Top Companies")
            top_companies = (
                apps_df["company"]
                .value_counts()
                .head(8)
                .rename_axis("Company")
                .reset_index(name="Count")
            )
            comp_chart = (
                alt.Chart(top_companies)
                .mark_bar()
                .encode(
                    y=alt.Y("Company:N", sort="-x", title=None),
                    x=alt.X("Count:Q", title=None),
                    tooltip=["Company", "Count"],
                )
                .properties(height=220)
            )
            st.altair_chart(comp_chart, use_container_width=True)

        st.divider()

        st.subheader("🗂️ All Applications")

        f1, f2, f3 = st.columns([2, 2, 1.5])
        with f1:
            search_q = st.text_input("🔎 Search company / title", placeholder="e.g. Intuit")
        with f2:
            status_filter = st.multiselect("Status", STATUSES, default=STATUSES)
        with f3:
            date_scope = st.selectbox(
                "Tracked", ["All time", "Today", "Last 7 days", "Last 30 days"]
            )

        view_df = apps_df[apps_df["status"].isin(status_filter)]
        if search_q:
            q = search_q.lower()
            view_df = view_df[
                view_df["company"].str.lower().str.contains(q, na=False)
                | view_df["title"].str.lower().str.contains(q, na=False)
            ]
        scope_days = {"Today": 0, "Last 7 days": 6, "Last 30 days": 29}
        if date_scope in scope_days:
            view_df = view_df[
                view_df["created_day"] >= today - pd.Timedelta(days=scope_days[date_scope])
            ]

        st.caption(
            f"Showing {len(view_df)} of {total} · Edit the **Status** column directly, then click Save."
        )

        editor_src = view_df[
            ["job_id", "company", "title", "status", "ats_score",
             "applied_at", "created_at", "job_url"]
        ].copy()
        editor_src["applied_at"] = editor_src["applied_at"].dt.tz_localize(None)
        editor_src["created_at"] = editor_src["created_at"].dt.tz_localize(None)
        editor_src = editor_src.reset_index(drop=True)

        edited = st.data_editor(
            editor_src,
            column_config={
                "job_id": None,
                "company": st.column_config.TextColumn("Company"),
                "title": st.column_config.TextColumn("Title"),
                "status": st.column_config.SelectboxColumn(
                    "Status", options=STATUSES, required=True
                ),
                "ats_score": st.column_config.TextColumn("ATS"),
                "applied_at": st.column_config.DatetimeColumn(
                    "Applied On", format="D MMM, h:mm a"
                ),
                "created_at": st.column_config.DatetimeColumn(
                    "Tracked On", format="D MMM, h:mm a"
                ),
                "job_url": st.column_config.LinkColumn("Job", display_text="View ↗️"),
            },
            disabled=["company", "title", "ats_score", "applied_at", "created_at", "job_url"],
            hide_index=True,
            use_container_width=True,
            key="tracker_editor",
        )

        changed = edited[edited["status"] != editor_src["status"]]
        if not changed.empty:
            if st.button(f"💾 Save {len(changed)} status change(s)", type="primary"):
                for _, r in changed.iterrows():
                    update_application_status_supabase(r["job_id"], r["status"])
                st.toast(f"Updated {len(changed)} application(s)!", icon="✅")
                st.rerun()

        st.divider()

        st.subheader("📝 Application Manager")

        job_options = {
            f"{row['company']} - {row['title']} ({row['status']})": row["job_id"]
            for _, row in apps_df.iterrows()
        }
        selected_label = st.selectbox(
            "Select an application to manage:", list(job_options.keys())
        )
        selected_id = job_options[selected_label]
        app = apps_df[apps_df["job_id"] == selected_id].iloc[0]

        col_d1, col_d2 = st.columns([2, 1])

        with col_d1:
            st.markdown(f"### **{app['title']}** at **{app['company']}**")

            qa1, qa2 = st.columns(2)
            with qa1:
                if app["job_url"]:
                    st.link_button(
                        "🔗 Open Original Job Posting",
                        app["job_url"],
                        use_container_width=True,
                    )
            with qa2:
                if app["status"] == "Tailored":
                    if st.button(
                        "✅ Mark as Applied (1-click)",
                        type="primary",
                        use_container_width=True,
                    ):
                        update_application_status_supabase(app["job_id"], "Applied")
                        st.toast("Marked as applied!", icon="🚀")
                        st.rerun()

            with st.form(f"update_form_{app['job_id']}"):
                current_status = app["status"] if app["status"] in STATUSES else "Tailored"
                new_status = st.selectbox(
                    "Update Status:",
                    options=STATUSES,
                    index=STATUSES.index(current_status),
                )
                new_notes = st.text_area(
                    "Notes (Recruiter contacts, call dates, follow-up actions):",
                    value=app["notes"] if app["notes"] else "",
                )
                if st.form_submit_button("💾 Save Status & Notes"):
                    update_application_status_supabase(app["job_id"], new_status, new_notes)
                    st.toast("Application status updated!", icon="✅")
                    st.rerun()

        with col_d2:
            st.markdown("#### **Resume File**")
            st.info(f"**ATS Match Score:** {app['ats_score']}")
            if pd.notna(app["applied_at"]):
                st.caption(f"Applied: {app['applied_at'].strftime('%b %d, %Y %I:%M %p')}")
            if app["pdf_path"]:
                pdf_bytes = download_pdf_from_supabase(app["pdf_path"])
                if pdf_bytes:
                    clean_comp = re.sub(
                        r"_+", "_", re.sub(r"[^a-zA-Z0-9]", "_", str(app["company"]).strip().lower())
                    ).strip("_") or "company"
                    st.download_button(
                        label="⬇️ Retrieve Saved Resume PDF",
                        data=pdf_bytes,
                        file_name=f"Sri_charan_ravva_{clean_comp}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
            else:
                st.write("No PDF associated with this record.")

            st.markdown("---")
            confirm_del = st.checkbox("Confirm delete", key=f"del_{app['job_id']}")
            if st.button("🗑️ Delete Record", type="secondary", disabled=not confirm_del):
                delete_application_supabase(app["job_id"], app["pdf_path"])
                st.toast("Application record removed.")
                st.rerun()