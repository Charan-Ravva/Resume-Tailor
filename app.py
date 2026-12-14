from datetime import datetime, timezone
import html
import io
import json
import logging
import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import altair as alt
from google import genai
from google.genai import types
from jobspy import scrape_jobs
import pandas as pd
import PyPDF2
import requests
import streamlit as st
from supabase import Client, create_client
from xhtml2pdf import pisa

# DuckDuckGo fallback import handling
try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

# Surfaces JobSpy's 429 / blocked errors in the Streamlit logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("job_scraper")

# --- CONFIGURATION ---
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")

# JSON mode requires the v1beta API version
client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(api_version="v1beta"),
)

LOCAL_TZ = "America/New_York"
STATUSES = ["Tailored", "Applied", "Interviewing", "Offer", "Rejected"]
# Anything past "Tailored" means you actually submitted it
APPLIED_STATUSES = ["Applied", "Interviewing", "Offer", "Rejected"]

# Real ATS domains. Used to query one at a time and to reject non-ATS URLs.
ATS_SITES: dict[str, list[str]] = {
    "Greenhouse": ["boards.greenhouse.io", "job-boards.greenhouse.io"],
    "Lever": ["jobs.lever.co"],
    "Ashby": ["jobs.ashbyhq.com"],
    "Workday": ["myworkdayjobs.com"],
}

TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "gh_jid",
    "gh_src",
    "lever-source",
    "lever-origin",
    "source",
    "src",
    "ref",
    "referrer",
    "fbclid",
    "gclid",
    "trk",
    "trid",
    "position",
    "pageNum",
}

DEFAULT_TITLE_EXPANSIONS: dict[str, list[str]] = {
    "marketing analyst": [
        "Marketing Data Analyst",
        "Marketing Operations Analyst",
    ],
    "marketing data analyst": [
        "Marketing Analyst",
        "Marketing Operations Analyst",
    ],
    "data analyst": [
        "Business Intelligence Analyst",
        "Product Data Analyst",
    ],
    "business analyst": [
        "Business Systems Analyst",
        "Operations Analyst",
    ],
}

# --- SUPABASE CONFIGURATION ---
SUPABASE_URL = st.secrets.get("SUPABASE_URL", "")
SUPABASE_KEY = st.secrets.get("SUPABASE_KEY", "")


@st.cache_resource
def get_supabase_client() -> Client | None:
    """Initializes and caches the Supabase client connection."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        return None
    return create_client(SUPABASE_URL, SUPABASE_KEY)


supabase_client = get_supabase_client()


# --- SUPABASE DATABASE & STORAGE HELPERS ---
@st.cache_data(ttl=60)
def fetch_all_applications_supabase() -> pd.DataFrame:
    """Fetches all applications from Supabase in batches to bypass the 1,000-row limit."""
    if not supabase_client:
        return pd.DataFrame()

    all_rows = []
    page_size = 1000
    start = 0

    while True:
        res = (
            supabase_client.table("applications")
            .select("*")
            .order("created_at", desc=True)
            .range(start, start + page_size - 1)
            .execute()
        )
        batch = res.data or []
        all_rows.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size

    return pd.DataFrame(all_rows) if all_rows else pd.DataFrame()


def save_application_supabase(
    job_id,
    company,
    title,
    location,
    job_url,
    ats_score,
    status,
    notes,
    pdf_bytes,
):
    """Saves record + PDF. Re-tailoring an existing job no longer resets
    its status/notes back to 'Tailored'."""
    if not supabase_client:
        return False

    pdf_filename = f"{job_id}.pdf"

    # 1. Upload PDF binary to 'resumes' bucket
    try:
        supabase_client.storage.from_("resumes").upload(
            path=pdf_filename,
            file=pdf_bytes,
            file_options={"content-type": "application/pdf", "upsert": "true"},
        )
    except Exception as e:
        st.warning(f"Note on PDF Storage upload: {e}")

    # 2. Insert new record, or refresh an existing one without touching status/notes
    existing = (
        supabase_client.table("applications")
        .select("job_id")
        .eq("job_id", job_id)
        .execute()
        .data
    )

    if existing:
        supabase_client.table("applications").update({
            "ats_score": str(ats_score),
            "pdf_path": pdf_filename,
            "job_url": job_url,
        }).eq("job_id", job_id).execute()
    else:
        supabase_client.table("applications").insert({
            "job_id": job_id,
            "company": company,
            "title": title,
            "location": location,
            "job_url": job_url,
            "ats_score": str(ats_score),
            "status": status,
            "notes": notes,
            "pdf_path": pdf_filename,
        }).execute()

    fetch_all_applications_supabase.clear()
    return True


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
    """Updates status (and optionally notes). Stamps applied_at the first
    time a job leaves 'Tailored'; clears it if moved back to 'Tailored'."""
    if not supabase_client:
        return

    payload: dict[str, Any] = {"status": status}
    if notes is not None:
        payload["notes"] = notes

    try:
        if status == "Tailored":
            payload["applied_at"] = None
        else:
            row = (
                supabase_client.table("applications")
                .select("applied_at")
                .eq("job_id", job_id)
                .execute()
                .data
            )
            if row and not row[0].get("applied_at"):
                payload["applied_at"] = datetime.now(timezone.utc).isoformat()
        supabase_client.table("applications").update(payload).eq(
            "job_id", job_id
        ).execute()
    except Exception:
        # applied_at column not created yet: fall back gracefully
        payload.pop("applied_at", None)
        supabase_client.table("applications").update(payload).eq(
            "job_id", job_id
        ).execute()

    fetch_all_applications_supabase.clear()


def delete_application_supabase(job_id, pdf_filename):
    """Deletes an application record and its PDF from Supabase."""
    if not supabase_client:
        return
    supabase_client.table("applications").delete().eq(
        "job_id", job_id
    ).execute()
    if pdf_filename:
        try:
            supabase_client.storage.from_("resumes").remove([pdf_filename])
        except Exception:
            pass
    fetch_all_applications_supabase.clear()


def prepare_dashboard_df(df):
    """Adds timezone-aware + day-level columns used by the dashboard."""
    df = df.copy()
    df["created_at"] = pd.to_datetime(
        df["created_at"], utc=True, errors="coerce"
    ).dt.tz_convert(LOCAL_TZ)

    if "applied_at" not in df.columns:
        df["applied_at"] = pd.NaT
    df["applied_at"] = pd.to_datetime(
        df["applied_at"], utc=True, errors="coerce"
    ).dt.tz_convert(LOCAL_TZ)

    # Legacy rows (no applied_at yet): fall back to created_at
    legacy = df["status"].isin(APPLIED_STATUSES) & df["applied_at"].isna()
    df.loc[legacy, "applied_at"] = df.loc[legacy, "created_at"]

    df["created_day"] = df["created_at"].dt.normalize().dt.tz_localize(None)
    df["applied_day"] = df["applied_at"].dt.normalize().dt.tz_localize(None)
    df["ats_num"] = pd.to_numeric(
        df["ats_score"].astype(str).str.rstrip("%"), errors="coerce"
    )
    df["notes"] = df["notes"].fillna("") if "notes" in df.columns else ""
    return df


# --- SEARCH, METADATA & DEDUPLICATION HELPERS ---
def expand_search_queries(
    primary_query: str, expand_related: bool = True
) -> list[str]:
    """Parses comma-separated job titles and optionally expands common variants."""
    raw_parts = [p.strip() for p in (primary_query or "").split(",") if p.strip()]
    ordered_queries: list[str] = []
    seen: set[str] = set()

    def _add(q: str) -> None:
        cleaned = re.sub(r"\s+", " ", q).strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            ordered_queries.append(cleaned)

    for part in raw_parts:
        _add(part)
        if expand_related:
            for variant in DEFAULT_TITLE_EXPANSIONS.get(part.lower(), []):
                _add(variant)

    return ordered_queries


def clean_html_description(raw_desc: Any) -> str:
    """Strips HTML tags/entities and normalizes whitespace into readable plain text."""
    if raw_desc is None or (isinstance(raw_desc, float) and pd.isna(raw_desc)):
        return ""
    text = str(raw_desc)
    if not text.strip():
        return ""

    # Replace block/list tags with newlines before stripping markup
    text = re.sub(
        r"<\s*(br|hr|/p|/div|/tr|/h[1-6]|li)\s*>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"<\s*li\b[^>]*>", "• ", text, flags=re.IGNORECASE
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def canonicalize_job_url(url: Any) -> str:
    """Strips common tracking query params while preserving meaningful job/posting IDs."""
    if not isinstance(url, str) or not url.strip():
        return ""
    raw = url.strip()
    try:
        parsed = urlparse(raw)
        if not parsed.scheme or not parsed.netloc:
            return raw
        host = parsed.netloc.lower()
        if host.startswith("www."):
            host = host[4:]

        kept_params = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in TRACKING_QUERY_PARAMS
            and not k.lower().startswith("utm_")
        ]
        clean_query = urlencode(kept_params)
        clean_path = parsed.path.rstrip("/") or "/"
        return urlunparse(
            (parsed.scheme.lower(), host, clean_path, "", clean_query, "")
        )
    except Exception:
        return raw


def normalize_location_and_work_mode(
    raw_location: Any, title: Any = "", description: Any = ""
) -> tuple[str, str]:
    """Normalizes location strings and infers work mode (Remote, Hybrid, On-site, Unspecified)."""
    loc = ""
    if raw_location is not None and not (
        isinstance(raw_location, float) and pd.isna(raw_location)
    ):
        loc = re.sub(r"\s+", " ", str(raw_location)).strip()

    combined_hints = f"{loc} {title or ''} {str(description or '')[:600]}".lower()

    if re.search(r"\b(remote|work from home|wfh|telecommute)\b", combined_hints):
        work_mode = "Remote"
    elif re.search(r"\bhybrid\b", combined_hints):
        work_mode = "Hybrid"
    elif loc:
        work_mode = "On-site"
    else:
        work_mode = "Unspecified"

    if not loc and work_mode == "Remote":
        loc = "Remote"
    elif not loc:
        loc = "United States"

    return loc, work_mode


def _parse_ats_title_and_company(
    raw_title: str, fallback_company: str = "Direct Employer"
) -> tuple[str, str]:
    """Extracts cleaner (title, company) pairs from ATS page titles."""
    cleaned = html.unescape(raw_title or "").strip()
    if not cleaned:
        return "Role", fallback_company

    cleaned = re.sub(r"^Job Application for\s+", "", cleaned, flags=re.IGNORECASE)
    if " at " in cleaned:
        title_part, company_part = cleaned.rsplit(" at ", 1)
        return title_part.strip() or cleaned, company_part.strip() or fallback_company
    if " - " in cleaned:
        parts = [p.strip() for p in cleaned.split(" - ") if p.strip()]
        if len(parts) >= 2:
            if (
                parts[-1].lower() in {"greenhouse", "lever", "ashby", "workday"}
                and len(parts) >= 3
            ):
                return parts[0], parts[1]
            return parts[0], parts[-1]
    return cleaned, fallback_company


def _fetch_greenhouse_api_description(url: str, timeout: float = 4.0) -> str:
    """Attempts to pull full job description text from Greenhouse's public job API when possible."""
    match = re.search(r"greenhouse\.io/([^/]+)/jobs/(\d+)", url)
    if not match:
        return ""
    board_token, job_id = match.group(1), match.group(2)
    api_url = f"https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs/{job_id}"
    try:
        resp = requests.get(api_url, timeout=timeout)
        if resp.status_code == 200:
            payload = resp.json()
            return clean_html_description(payload.get("content", ""))
    except Exception:
        return ""
    return ""


def _fetch_lever_api_description(url: str, timeout: float = 4.0) -> str:
    """Attempts to pull full job description text from Lever's public postings API when possible."""
    match = re.search(
        r"jobs\.lever\.co/([^/]+)/([a-f0-9-]+)", url, flags=re.IGNORECASE
    )
    if not match:
        return ""
    company_slug, posting_id = match.group(1), match.group(2)
    api_url = f"https://api.lever.co/v0/postings/{company_slug}/{posting_id}"
    try:
        resp = requests.get(api_url, timeout=timeout)
        if resp.status_code == 200:
            payload = resp.json()
            chunks = [
                payload.get("descriptionPlain")
                or payload.get("description")
                or "",
                payload.get("additionalPlain")
                or payload.get("additional")
                or "",
            ]
            for lst in payload.get("lists") or []:
                if isinstance(lst, dict):
                    chunks.append(lst.get("text") or "")
                    chunks.append(lst.get("content") or "")
            return clean_html_description("\n\n".join(c for c in chunks if c))
    except Exception:
        return ""
    return ""


def search_direct_ats(
    job_title: str,
    location: str = "United States",
    max_results: int = 20,
    hours_old: int = 168,
) -> pd.DataFrame:
    """Searches real ATS portals (Greenhouse, Lever, Ashby, Workday) cleanly with
    per-domain isolation, timeout protection, and full-description enrichment where available."""
    if DDGS is None:
        logger.warning("DDGS library not installed; skipping direct ATS search.")
        return pd.DataFrame()

    timelimit = "d" if hours_old <= 24 else "w" if hours_old <= 168 else "m"
    per_site = max(
        3, min(10, (max_results + len(ATS_SITES) - 1) // len(ATS_SITES))
    )

    jobs: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    try:
        ddgs_ctx = DDGS(timeout=8)
    except TypeError:
        ddgs_ctx = DDGS()

    try:
        with ddgs_ctx as ddgs:
            for platform, domains in ATS_SITES.items():
                for domain in domains:
                    query = f'site:{domain} "{job_title}"'
                    results = []
                    try:
                        results = list(
                            ddgs.text(
                                query, max_results=per_site, timelimit=timelimit
                            )
                            or []
                        )
                    except Exception as domain_err:
                        try:
                            fallback_q = f"site:{domain} {job_title}"
                            results = list(
                                ddgs.text(
                                    fallback_q,
                                    max_results=per_site,
                                    timelimit=timelimit,
                                )
                                or []
                            )
                        except Exception as fallback_err:
                            logger.warning(
                                "Direct ATS search failed for %s (%s): %s",
                                platform,
                                domain,
                                fallback_err or domain_err,
                            )
                            continue

                    for item in results:
                        raw_url = (item.get("href") or "").strip()
                        if not raw_url or domain not in raw_url.lower():
                            continue

                        clean_url = canonicalize_job_url(raw_url)
                        if clean_url in seen_urls:
                            continue
                        seen_urls.add(clean_url)

                        title, company = _parse_ats_title_and_company(
                            item.get("title", ""), fallback_company=platform
                        )
                        snippet = clean_html_description(item.get("body", ""))

                        full_desc = ""
                        if platform == "Greenhouse":
                            full_desc = _fetch_greenhouse_api_description(
                                clean_url
                            )
                        elif platform == "Lever":
                            full_desc = _fetch_lever_api_description(clean_url)

                        description = (
                            full_desc
                            if len(full_desc) > len(snippet)
                            else snippet
                        )
                        norm_loc, work_mode = normalize_location_and_work_mode(
                            location, title=title, description=description
                        )

                        jobs.append({
                            "site": platform,
                            "title": title,
                            "company": company,
                            "location": norm_loc,
                            "work_mode": work_mode,
                            "job_url": clean_url,
                            "description": description,
                            "date_posted": "Recent",
                        })
                        if len(jobs) >= max_results:
                            return pd.DataFrame(jobs)
    except Exception as e:
        logger.warning("Direct portal search outer error: %s", e)
        st.warning(f"Note on direct portal search: {e}")

    return pd.DataFrame(jobs)


def normalize_text(text: Any) -> str:
    """Normalizes strings for duplicate matching."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"[^a-zA-Z0-9]", "", text.lower())


def _enrich_and_normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes columns, cleans descriptions/URLs, and derives work_mode on a DataFrame."""
    out = df.copy()
    for col, default in [
        ("site", "Unknown"),
        ("title", ""),
        ("company", ""),
        ("location", ""),
        ("date_posted", "Recent"),
        ("job_url", ""),
        ("description", ""),
    ]:
        if col not in out.columns:
            out[col] = default

    out["site"] = out["site"].fillna("Unknown").astype(str).str.strip()
    out["title"] = out["title"].fillna("").astype(str).str.strip()
    out["company"] = out["company"].fillna("").astype(str).str.strip()
    out["date_posted"] = (
        out["date_posted"].fillna("Recent").astype(str).str.strip()
    )
    out["job_url"] = out["job_url"].apply(canonicalize_job_url)
    out["description"] = out["description"].apply(clean_html_description)

    locs: list[str] = []
    modes: list[str] = []
    for row in out.itertuples(index=False):
        n_loc, w_mode = normalize_location_and_work_mode(
            getattr(row, "location", ""),
            title=getattr(row, "title", ""),
            description=getattr(row, "description", ""),
        )
        locs.append(n_loc)
        modes.append(w_mode)

    out["location"] = locs
    out["work_mode"] = modes
    return out


def merge_and_deduplicate_jobs(df_list: list[pd.DataFrame]) -> pd.DataFrame:
    """Combines DataFrames, normalizes metadata, and deduplicates by canonical URL
    first and (normalized_company, normalized_title) second, keeping the highest-priority source."""
    valid_dfs = [
        _enrich_and_normalize_df(df)
        for df in df_list
        if isinstance(df, pd.DataFrame) and not df.empty
    ]
    if not valid_dfs:
        return pd.DataFrame()

    combined_df = pd.concat(valid_dfs, ignore_index=True)

    # Filter out completely empty titles/URLs
    combined_df = combined_df[
        (combined_df["title"] != "") | (combined_df["job_url"] != "")
    ].copy()
    if combined_df.empty:
        return pd.DataFrame()

    platform_priority = {
        "Greenhouse": 1,
        "Lever": 2,
        "Ashby": 3,
        "Workday": 4,
        "linkedin": 5,
        "indeed": 6,
        "zip_recruiter": 7,
        "glassdoor": 8,
    }
    combined_df["priority"] = combined_df["site"].map(
        lambda x: platform_priority.get(x, 99)
    )
    combined_df["desc_len"] = combined_df["description"].str.len()

    # Prefer higher-priority source first, then richer description
    combined_df = combined_df.sort_values(
        by=["priority", "desc_len"], ascending=[True, False]
    )

    # Pass 1: Deduplicate exact canonical URLs
    has_url = combined_df["job_url"] != ""
    url_deduped = combined_df[has_url].drop_duplicates(
        subset=["job_url"], keep="first"
    )
    no_url = combined_df[~has_url]
    combined_df = pd.concat([url_deduped, no_url], ignore_index=True)

    # Pass 2: Deduplicate by composite (normalized_company, normalized_title) when both exist
    norm_company = combined_df["company"].apply(normalize_text)
    norm_title = combined_df["title"].apply(normalize_text)
    has_both = (norm_company != "") & (norm_title != "")

    combined_df["company_title_key"] = ""
    combined_df.loc[has_both, "company_title_key"] = (
        norm_company[has_both] + "_" + norm_title[has_both]
    )

    with_key = combined_df[
        combined_df["company_title_key"] != ""
    ].drop_duplicates(subset=["company_title_key"], keep="first")
    without_key = combined_df[combined_df["company_title_key"] == ""]

    deduped_df = pd.concat([with_key, without_key], ignore_index=True)
    deduped_df = deduped_df.sort_values(
        by=["priority", "desc_len"], ascending=[True, False]
    ).drop(
        columns=["priority", "desc_len", "company_title_key"], errors="ignore"
    )

    # Guarantee all expected columns exist and are cleanly normalized
    return _enrich_and_normalize_df(deduped_df).reset_index(drop=True)


def filter_scraped_jobs(
    df: pd.DataFrame,
    keyword_filter: str = "",
    remote_only: bool = False,
) -> pd.DataFrame:
    """Applies instant in-memory filtering by keyword and remote work mode."""
    if df is None or df.empty:
        return pd.DataFrame()

    filtered = _enrich_and_normalize_df(df)
    if remote_only:
        filtered = filtered[filtered["work_mode"] == "Remote"]

    kw = (keyword_filter or "").strip().lower()
    if kw:
        terms = [t.strip() for t in kw.split(",") if t.strip()]
        if terms:
            mask = pd.Series(False, index=filtered.index)
            title_s = filtered["title"].fillna("").str.lower()
            comp_s = filtered["company"].fillna("").str.lower()
            desc_s = filtered["description"].fillna("").str.lower()
            for term in terms:
                mask = (
                    mask
                    | title_s.str.contains(re.escape(term), regex=True)
                    | comp_s.str.contains(re.escape(term), regex=True)
                    | desc_s.str.contains(re.escape(term), regex=True)
                )
            filtered = filtered[mask]

    return filtered.reset_index(drop=True)


# --- SESSION STATE INITIALIZATION ---
if "selected_jd" not in st.session_state:
    st.session_state.selected_jd = ""
if "selected_company" not in st.session_state:
    st.session_state.selected_company = ""
if "selected_title" not in st.session_state:
    st.session_state.selected_title = ""
if "selected_location" not in st.session_state:
    st.session_state.selected_location = ""
if "selected_job_url" not in st.session_state:
    st.session_state.selected_job_url = ""
if "search_debug" not in st.session_state:
    st.session_state.search_debug = ""
if "scraper_keyword_filter" not in st.session_state:
    st.session_state.scraper_keyword_filter = ""
if "scraper_remote_only" not in st.session_state:
    st.session_state.scraper_remote_only = False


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

    # Safety blocks or empty candidates can return None for response.text
    if not response.text:
        raise ValueError(
            "Gemini returned an empty response. Try again or shorten the"
            " job description."
        )

    # Defensively strip markdown code fences in case the model adds them
    raw = response.text.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


def create_pdf(data):
    """Compiles JSON data structure into formatted PDF file."""
    linkedin_raw = data["contact"].get(
        "linkedin", "www.linkedin.com/in/charanravva"
    )
    linkedin_url = (
        linkedin_raw
        if linkedin_raw.startswith("http")
        else f"https://{linkedin_raw}"
    )
    # Show a clean "LinkedIn" label instead of the full URL
    linkedin_html = f'<a href="{linkedin_url}">LinkedIn</a>'

    skills_html = ""
    for category, skills in data.get("technical_skills", {}).items():
        skills_html += f"""
        <p style="margin: 2px 0; font-size: 9.5pt;">
            <strong>{category}:</strong> {", ".join(skills)}
        </p>
        """

    experience_html = ""
    for job in data.get("professional_experience", []):
        bullets_html = "".join([
            f"<li style='margin-bottom: 2px; font-size: 9.5pt;'>{b}</li>"
            for b in job.get("bullets", [])
        ])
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
        body {{ font-family: Arial; color: #111111; text-align: justify; line-height: 1.25; font-size: 9pt; }}
        .name {{ text-align: center; font-size: 16pt; font-weight: bold; margin-bottom: 2px; }}
        .contact {{ text-align: center; font-size: 9.5pt; margin-bottom: 10px; color: #111111; }}
        .contact a {{ color: #0066CC; text-decoration: underline; }}
        .section-title {{
            font-size: 11pt; font-weight: bold; text-transform: uppercase;
            border-bottom: 1px solid #222222; margin-top: 8px; margin-bottom: 4px;
            padding-bottom: 1px; page-break-after: avoid; -pdf-keep-with-next: true;
        }}
        .summary {{ font-size: 9.5pt; text-align: justify; margin-bottom: 6px; }}
        .job-block {{ margin-bottom: 6px; }}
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


# --- STREAMLIT UI SETUP ---
st.set_page_config(page_title="AI Resume Tailor & Job Tracker", layout="wide")

tab1, tab2, tab3 = st.tabs([
    "🔍 Job Scraper",
    "🎯 Resume Tailor",
    "📊 Application Tracker Dashboard",
])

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

    col_a, col_b, col_c, col_d = st.columns([2.2, 1.5, 1.3, 1])
    with col_a:
        search_term = st.text_input(
            "Job Title Query (comma-separated allowed)",
            value="Marketing Analyst",
            help="Enter one or multiple titles separated by commas, e.g., Marketing Analyst, Marketing Data Analyst",
        )
    with col_b:
        location = st.text_input("Location", value="United States")
    with col_c:
        selected_timeframe = st.selectbox(
            "Date Posted", options=list(timeframe_map.keys()), index=0
        )
    with col_d:
        results_num = st.number_input(
            "Max Results", min_value=10, max_value=100, value=25
        )

    col_s1, col_s2, col_s3 = st.columns([2.4, 1.3, 1.3])
    with col_s1:
        boards = st.multiselect(
            "Target Platforms",
            ["linkedin", "indeed", "zip_recruiter", "glassdoor"],
            default=["linkedin", "indeed"],
        )
    with col_s2:
        include_direct_ats = st.checkbox(
            "Include Direct Portals (Greenhouse, Lever, Ashby, Workday)",
            value=True,
        )
        expand_variants = st.checkbox(
            "Auto-expand related title variants",
            value=True,
            help="Adds common adjacent role titles (e.g., Marketing Data Analyst, Marketing Operations Analyst).",
        )
    with col_s3:
        fetch_li_desc = st.checkbox(
            "Fetch full LinkedIn descriptions",
            value=False,
            help=(
                "Slower and more likely to get blocked on cloud hosts."
                " Leave off if LinkedIn returns nothing."
            ),
        )

    if st.button("Search Fresh Postings", type="primary"):
        st.session_state.pop("jobs_df", None)
        st.session_state.search_debug = ""
        selected_hours = timeframe_map[selected_timeframe]
        queries = expand_search_queries(
            search_term, expand_related=expand_variants
        )
        debug_lines: list[str] = []

        if not queries:
            st.warning("Please enter at least one job title query.")
        else:
            with st.spinner(
                f"Scraping {len(queries)} title query variant(s) from the"
                f" {selected_timeframe.lower()}..."
            ):
                jobspy_frames: list[pd.DataFrame] = []
                ats_frames: list[pd.DataFrame] = []
                per_query_limit = max(
                    10, (results_num + len(queries) - 1) // len(queries)
                )
                jobspy_errors: list[str] = []

                for q_title in queries:
                    if boards:
                        try:
                            df_q = scrape_jobs(
                                site_name=boards,
                                search_term=q_title,
                                location=location,
                                results_wanted=per_query_limit,
                                hours_old=selected_hours,
                                country_indeed="USA",
                                linkedin_fetch_description=fetch_li_desc,
                            )
                            if (
                                isinstance(df_q, pd.DataFrame)
                                and not df_q.empty
                            ):
                                jobspy_frames.append(df_q)
                        except Exception as jb_err:
                            logger.warning(
                                "JobSpy failed for query '%s': %s",
                                q_title,
                                jb_err,
                            )
                            jobspy_errors.append(f"{q_title}: {jb_err}")

                    if include_direct_ats:
                        try:
                            df_a = search_direct_ats(
                                job_title=q_title,
                                location=location,
                                max_results=per_query_limit,
                                hours_old=selected_hours,
                            )
                            if (
                                isinstance(df_a, pd.DataFrame)
                                and not df_a.empty
                            ):
                                ats_frames.append(df_a)
                        except Exception as ats_err:
                            logger.warning(
                                "Direct ATS failed for query '%s': %s",
                                q_title,
                                ats_err,
                            )

                df_jobspy = (
                    pd.concat(jobspy_frames, ignore_index=True)
                    if jobspy_frames
                    else pd.DataFrame()
                )
                df_ats = (
                    pd.concat(ats_frames, ignore_index=True)
                    if ats_frames
                    else pd.DataFrame()
                )

                debug_lines.append(
                    f"Queries ({len(queries)}): {', '.join(queries)}"
                )
                debug_lines.append(f"JobSpy raw: {len(df_jobspy)}")
                if include_direct_ats:
                    debug_lines.append(f"Direct ATS raw: {len(df_ats)}")

                if jobspy_errors and df_jobspy.empty:
                    st.warning(
                        "Some JobSpy board requests encountered issues; using"
                        " available results."
                    )

                # Merge and deduplicate current search results
                final_jobs_df = merge_and_deduplicate_jobs([df_ats, df_jobspy])
                debug_lines.append(f"After dedupe: {len(final_jobs_df)}")

                # Filter out jobs already saved in Supabase tracker
                tracked_apps = fetch_all_applications_supabase()
                if not tracked_apps.empty and not final_jobs_df.empty:
                    tracked_keys = set(
                        tracked_apps["company"].apply(normalize_text)
                        + "_"
                        + tracked_apps["title"].apply(normalize_text)
                    )
                    tracked_urls = set()
                    if "job_url" in tracked_apps.columns:
                        tracked_urls = {
                            canonicalize_job_url(u)
                            for u in tracked_apps["job_url"].dropna()
                            if str(u).strip()
                        }

                    final_jobs_df["check_key"] = (
                        final_jobs_df["company"].apply(normalize_text)
                        + "_"
                        + final_jobs_df["title"].apply(normalize_text)
                    )
                    final_jobs_df["check_url"] = final_jobs_df["job_url"].apply(
                        canonicalize_job_url
                    )

                    not_tracked_mask = ~final_jobs_df["check_key"].isin(
                        tracked_keys
                    )
                    if tracked_urls:
                        not_tracked_mask = not_tracked_mask & (
                            ~final_jobs_df["check_url"].isin(tracked_urls)
                        )

                    final_jobs_df = final_jobs_df[not_tracked_mask].drop(
                        columns=["check_key", "check_url"], errors="ignore"
                    )
                    debug_lines.append(
                        f"After removing already-tracked: {len(final_jobs_df)}"
                    )

                if not final_jobs_df.empty:
                    st.session_state.jobs_df = final_jobs_df.reset_index(
                        drop=True
                    )
                    st.success(
                        f"Found {len(final_jobs_df)} fresh, un-tracked jobs!"
                    )
                else:
                    st.warning(
                        "No new untracked jobs found matching your criteria"
                        f" within the {selected_timeframe.lower()}."
                    )

        st.session_state.search_debug = " · ".join(debug_lines)

    if st.session_state.search_debug:
        st.caption(f"🛠️ {st.session_state.search_debug}")

    # Render cached results table with instant local filters
    if "jobs_df" in st.session_state and not st.session_state.jobs_df.empty:
        cached_df = st.session_state.jobs_df
        display_cols = [
            "site",
            "title",
            "company",
            "location",
            "work_mode",
            "date_posted",
            "job_url",
        ]

        if "work_mode" not in cached_df.columns:
            st.session_state.pop("jobs_df", None)
            st.rerun()

        fc1, fc2, fc3 = st.columns([2.5, 1.2, 0.8])
        with fc1:
            keyword_q = st.text_input(
                "⚡ Instant filter (title, company, or description)",
                key="scraper_keyword_filter",
                placeholder=(
                    "e.g., SQL, Tableau, experimentation, or comma-separated"
                    " terms"
                ),
            )
        with fc2:
            remote_only = st.checkbox(
                "Remote only",
                key="scraper_remote_only",
            )
        with fc3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Reset Filters", use_container_width=True):
                st.session_state.scraper_keyword_filter = ""
                st.session_state.scraper_remote_only = False
                st.rerun()

        df = filter_scraped_jobs(
            cached_df,
            keyword_filter=keyword_q,
            remote_only=remote_only,
        )

        for col in display_cols:
            if col not in df.columns:
                df[col] = "Unspecified" if col == "work_mode" else ""

        st.caption(
            f"Showing {len(df)} of {len(cached_df)} cached jobs · Click"
            " **Apply ↗️** to view the job, or click any row to select and"
            " import it."
        )

        if df.empty:
            st.info(
                "No cached jobs match the current instant filter. Adjust or"
                " reset filters above."
            )
        else:
            event = st.dataframe(
                df[display_cols],
                column_config={
                    "job_url": st.column_config.LinkColumn(
                        "Apply",
                        display_text="Apply ↗️",
                        help="Click to open application page",
                    ),
                    "site": st.column_config.TextColumn("Platform"),
                    "title": st.column_config.TextColumn("Job Title"),
                    "company": st.column_config.TextColumn("Company"),
                    "location": st.column_config.TextColumn("Location"),
                    "work_mode": st.column_config.TextColumn("Mode"),
                    "date_posted": st.column_config.TextColumn("Posted"),
                },
                on_select="rerun",
                selection_mode="single-row",
                use_container_width=True,
                hide_index=True,
            )

            selected_rows = event.selection.get("rows", [])

            if selected_rows:
                selected_index = selected_rows[0]
                selected_row = df.iloc[selected_index]

                st.markdown("---")
                st.markdown(
                    f"### Selected: **{selected_row['title']}** at"
                    f" **{selected_row['company']}**"
                    f" ({selected_row['work_mode']})"
                )

                col_act1, col_act2 = st.columns([1, 2])
                with col_act1:
                    st.link_button(
                        "🔗 Open Job Page",
                        selected_row["job_url"],
                        use_container_width=True,
                    )
                with col_act2:
                    if st.button(
                        "➡️ Import Description into Resume Tailor",
                        type="primary",
                        use_container_width=True,
                    ):
                        st.session_state.selected_jd = selected_row.get(
                            "description", ""
                        )
                        st.session_state.selected_company = selected_row.get(
                            "company", ""
                        )
                        st.session_state.selected_title = selected_row.get(
                            "title", ""
                        )
                        st.session_state.selected_location = selected_row.get(
                            "location", ""
                        )
                        st.session_state.selected_job_url = selected_row.get(
                            "job_url", ""
                        )
                        st.toast(
                            "Job imported! Switch to the Resume Tailor tab.",
                            icon="🎯",
                        )

                with st.expander("Preview Full Job Description"):
                    st.write(
                        selected_row.get(
                            "description", "No description available."
                        )
                    )
            else:
                st.info(
                    "👆 Click on any job row above to select it for auto-fill."
                )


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
            with st.spinner(
                "Analyzing data and generating your optimized resume"
                " document..."
            ):
                try:
                    base_text = extract_text_from_pdf(uploaded_resume)
                    result_data = tailor_resume(base_text, job_description)
                    pdf_buffer = create_pdf(result_data)

                    if pdf_buffer:
                        st.success("Resume Tailored and Formatted Successfully!")
                        st.metric(
                            label="Estimated ATS Match Score",
                            value=result_data.get(
                                "estimated_ats_score", "N/A"
                            ),
                        )
                        st.info(
                            "**Optimization Summary:**"
                            f" {result_data.get('explanation', '')}"
                        )

                        colA, colB = st.columns(2)
                        with colA:
                            with st.expander("✅ Keywords Integrated"):
                                st.write(
                                    ", ".join(
                                        result_data.get("added_keywords", [])
                                    )
                                )
                        with colB:
                            with st.expander("❌ Omitted Keywords"):
                                st.write(
                                    ", ".join(
                                        result_data.get("missing_keywords", [])
                                    )
                                )

                        # FORMAT FILENAME STRICTLY AS Sri_charan_ravva_<company_name>.pdf
                        clean_company = (
                            re.sub(
                                r"[^a-zA-Z0-9]",
                                "_",
                                company_name.strip().lower(),
                            )
                            if company_name
                            else "company"
                        )
                        clean_company = re.sub(
                            r"_+", "_", clean_company
                        ).strip("_")

                        download_filename = (
                            f"Sri_charan_ravva_{clean_company}.pdf"
                        )

                        # Retrieve or fallback title for database storing
                        stored_title = (
                            st.session_state.get("selected_title")
                            or "Target Role"
                        )
                        job_id = f"{clean_company}_{re.sub(r'[^a-zA-Z0-9]', '_', stored_title.lower())}"

                        # Save record and upload PDF to Supabase
                        save_success = save_application_supabase(
                            job_id=job_id,
                            company=company_name or "Target Company",
                            title=stored_title,
                            location=st.session_state.get(
                                "selected_location", "USA"
                            ),
                            job_url=st.session_state.get(
                                "selected_job_url", ""
                            ),
                            ats_score=result_data.get(
                                "estimated_ats_score", "N/A"
                            ),
                            status="Tailored",
                            notes=result_data.get("explanation", ""),
                            pdf_bytes=pdf_buffer.getvalue(),
                        )
                        if save_success:
                            st.toast(
                                "Saved application record and PDF to Supabase!",
                                icon="☁️",
                            )

                        st.download_button(
                            label="⬇️ Download Optimized Resume (.pdf)",
                            data=pdf_buffer,
                            file_name=download_filename,
                            mime="application/pdf",
                            type="primary",
                        )
                    else:
                        st.error(
                            "The PDF rendering engine encountered a layout"
                            " error processing the generated text."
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
        st.info(
            "No applications tracked yet. Tailor a resume to populate this"
            " tracker!"
        )
    else:
        apps_df = prepare_dashboard_df(raw_df)

        now = pd.Timestamp.now(tz=LOCAL_TZ)
        today = pd.Timestamp(now.date())
        yesterday = today - pd.Timedelta(days=1)

        applied_df = apps_df[apps_df["status"].isin(APPLIED_STATUSES)]

        def count_between(series, start, end):
            return int(((series >= start) & (series <= end)).sum())

        applied_today = count_between(applied_df["applied_day"], today, today)
        applied_yday = count_between(
            applied_df["applied_day"], yesterday, yesterday
        )
        last7 = count_between(
            applied_df["applied_day"], today - pd.Timedelta(days=6), today
        )
        prev7 = count_between(
            applied_df["applied_day"],
            today - pd.Timedelta(days=13),
            today - pd.Timedelta(days=7),
        )

        # Streak of consecutive days with at least one application
        days_with_apps = set(applied_df["applied_day"].dropna())
        cursor = today if today in days_with_apps else yesterday
        streak = 0
        while cursor in days_with_apps:
            streak += 1
            cursor -= pd.Timedelta(days=1)

        # ---------- TODAY'S FOCUS ----------
        st.subheader(f"🔥 Today · {now.strftime('%A, %b %d')}")
        t1, t2, t3, t4 = st.columns([1.2, 1.2, 1.2, 1.6])
        with t4:
            daily_goal = st.number_input(
                "Daily goal",
                min_value=1,
                max_value=200,
                value=10,
                key="daily_goal",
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

        # ---------- PIPELINE KPIs ----------
        total = len(apps_df)
        n_applied = len(applied_df)
        n_interview = int(
            apps_df["status"].isin(["Interviewing", "Offer"]).sum()
        )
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
        k6.metric(
            "Avg ATS Match",
            f"{avg_ats:.1f}%" if pd.notna(avg_ats) else "N/A",
        )

        st.divider()

        # ---------- ACTIVITY CHARTS ----------
        range_choice = st.radio(
            "Chart range",
            ["7 days", "14 days", "30 days", "90 days", "All time"],
            index=2,
            horizontal=True,
        )
        if range_choice == "All time":
            start_day = apps_df["created_day"].min()
        else:
            start_day = today - pd.Timedelta(
                days=int(range_choice.split()[0]) - 1
            )
        all_days = pd.date_range(start_day, today, freq="D")

        tailored_daily = (
            apps_df.groupby("created_day")
            .size()
            .reindex(all_days, fill_value=0)
        )
        applied_daily = (
            applied_df.groupby("applied_day")
            .size()
            .reindex(all_days, fill_value=0)
        )

        daily_long = pd.DataFrame({
            "Day": list(all_days) * 2,
            "Type": ["Tailored"] * len(all_days) + ["Applied"] * len(all_days),
            "Count": list(tailored_daily.values) + list(applied_daily.values),
        })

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
                cum_range = pd.date_range(
                    applied_df["applied_day"].min(), today, freq="D"
                )
                cumulative = (
                    applied_df.groupby("applied_day")
                    .size()
                    .reindex(cum_range, fill_value=0)
                    .cumsum()
                )
                cum_df = pd.DataFrame({
                    "Day": cumulative.index,
                    "Total Applied": cumulative.values,
                })
                cum_chart = (
                    alt.Chart(cum_df)
                    .mark_area(line=True, opacity=0.25)
                    .encode(
                        x=alt.X(
                            "Day:T", title=None, axis=alt.Axis(format="%b %d")
                        ),
                        y=alt.Y("Total Applied:Q", title=None),
                        tooltip=["Day:T", "Total Applied:Q"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(cum_chart, use_container_width=True)

        cC, cD, cE = st.columns([1.2, 1, 1])
        with cC:
            st.markdown("##### 🪜 Pipeline Funnel")
            funnel = [
                ("Tracked", total),
                ("Applied", n_applied),
                ("Interviewing / Offer", n_interview),
                ("Offer", n_offer),
            ]
            for label, val in funnel:
                pct = val / total if total else 0
                st.progress(pct, text=f"{label}: {val}")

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

        # ---------- TRACKER TABLE (filter + bulk edit) ----------
        st.subheader("🗂️ All Applications")

        f1, f2, f3 = st.columns([2, 2, 1.5])
        with f1:
            search_q = st.text_input(
                "🔎 Search company / title", placeholder="e.g. Intuit"
            )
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
                view_df["created_day"]
                >= today - pd.Timedelta(days=scope_days[date_scope])
            ]

        st.caption(
            f"Showing {len(view_df)} of {total} · Edit the **Status** column"
            " directly, then click Save."
        )

        editor_src = view_df[[
            "job_id",
            "company",
            "title",
            "status",
            "ats_score",
            "applied_at",
            "created_at",
            "job_url",
        ]].copy()
        editor_src["applied_at"] = editor_src["applied_at"].dt.tz_localize(None)
        editor_src["created_at"] = editor_src["created_at"].dt.tz_localize(None)
        editor_src = editor_src.reset_index(drop=True)

        edited = st.data_editor(
            editor_src,
            column_config={
                "job_id": None,  # hidden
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
                "job_url": st.column_config.LinkColumn(
                    "Job", display_text="View ↗️"
                ),
            },
            disabled=[
                "company",
                "title",
                "ats_score",
                "applied_at",
                "created_at",
                "job_url",
            ],
            hide_index=True,
            use_container_width=True,
            key="tracker_editor",
        )

        changed = edited[edited["status"] != editor_src["status"]]
        if not changed.empty:
            if st.button(
                f"💾 Save {len(changed)} status change(s)", type="primary"
            ):
                for _, r in changed.iterrows():
                    update_application_status_supabase(r["job_id"], r["status"])
                st.toast(f"Updated {len(changed)} application(s)!", icon="✅")
                st.rerun()

        st.divider()

        # ---------- APPLICATION MANAGER ----------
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
                        update_application_status_supabase(
                            app["job_id"], "Applied"
                        )
                        st.toast("Marked as applied!", icon="🚀")
                        st.rerun()

            with st.form(f"update_form_{app['job_id']}"):
                current_status = (
                    app["status"] if app["status"] in STATUSES else "Tailored"
                )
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
                    update_application_status_supabase(
                        app["job_id"], new_status, new_notes
                    )
                    st.toast("Application status updated!", icon="✅")
                    st.rerun()

        with col_d2:
            st.markdown("#### **Resume File**")
            st.info(f"**ATS Match Score:** {app['ats_score']}")
            if pd.notna(app["applied_at"]):
                st.caption(
                    f"Applied: {app['applied_at'].strftime('%b %d, %Y %I:%M %p')}"
                )
            if app["pdf_path"]:
                pdf_bytes = download_pdf_from_supabase(app["pdf_path"])
                if pdf_bytes:
                    st.download_button(
                        label="⬇️ Retrieve Saved Resume PDF",
                        data=pdf_bytes,
                        file_name=f"Sri_charan_ravva_{app['company']}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
            else:
                st.write("No PDF associated with this record.")

            st.markdown("---")
            confirm_del = st.checkbox(
                "Confirm delete", key=f"del_{app['job_id']}"
            )
            if st.button(
                "🗑️ Delete Record", type="secondary", disabled=not confirm_del
            ):
                delete_application_supabase(app["job_id"], app["pdf_path"])
                st.toast("Application record removed.")
                st.rerun()