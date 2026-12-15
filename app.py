import inspect
import io
import json
import logging
import re
import time
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import PyPDF2
import streamlit as st
from google import genai
from google.genai import types
from supabase import Client, create_client
from xhtml2pdf import pisa

# Safe import for jobspy
try:
    from jobspy import scrape_jobs

    JOBSPY_AVAILABLE = True
except ImportError:
    JOBSPY_AVAILABLE = False

# Safe import for DuckDuckGo search fallback
try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

ATS_SITES = {
    "Greenhouse": ["boards.greenhouse.io", "job-boards.greenhouse.io"],
    "Lever": ["jobs.lever.co"],
    "Ashby": ["jobs.ashbyhq.com"],
    "Workday": ["myworkdayjobs.com"],
}

PLATFORM_PRIORITY = {
    "Greenhouse": 1,
    "Lever": 2,
    "Ashby": 3,
    "Workday": 4,
    "Career Portal": 5,
    "indeed": 6,
    "zip_recruiter": 7,
    "glassdoor": 8,
    "linkedin": 9,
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
def fetch_all_applications_supabase():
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

    payload = {"status": status}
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


# --- SEARCH & DEDUPLICATION HELPERS ---
def normalize_text(text):
    """Normalizes strings for duplicate matching."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"[^a-zA-Z0-9]", "", text.lower())


def parse_csv_terms(raw_text: str, fallback: list[str]) -> list[str]:
    """Splits comma-separated input into clean non-empty terms."""
    if not raw_text or not raw_text.strip():
        return fallback
    items = [part.strip() for part in raw_text.split(",") if part.strip()]
    return items or fallback


def scrape_jobspy_multi(
    queries: list[str],
    locations: list[str],
    boards: list[str],
    hours_old: int,
    results_per_query: int = 25,
    fetch_li_desc: bool = False,
    pause_seconds: float = 1.2,
) -> tuple[pd.DataFrame, list[str]]:
    """Runs JobSpy across multiple queries and locations with version-safe kwargs."""
    frames = []
    notes = []

    if not JOBSPY_AVAILABLE:
        return pd.DataFrame(), ["python-jobspy is not installed."]
    if not boards:
        return pd.DataFrame(), notes

    sig = inspect.signature(scrape_jobs)
    has_hours_old = "hours_old" in sig.parameters
    has_li_desc = "linkedin_fetch_description" in sig.parameters
    has_country_indeed = "country_indeed" in sig.parameters

    for q in queries:
        for loc in locations:
            try:
                jobspy_args = {
                    "site_name": boards,
                    "search_term": q,
                    "location": loc,
                    "results_wanted": results_per_query,
                }
                if has_country_indeed:
                    jobspy_args["country_indeed"] = "USA"
                if has_hours_old:
                    jobspy_args["hours_old"] = hours_old
                if has_li_desc:
                    jobspy_args["linkedin_fetch_description"] = fetch_li_desc

                df = scrape_jobs(**jobspy_args)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    df = df.copy()
                    df["query_used"] = q
                    frames.append(df)
            except Exception as exc:
                msg = f"JobSpy ({q} @ {loc}): {exc}"
                logger.warning(msg)
                notes.append(msg)
            time.sleep(pause_seconds)

    if not frames:
        return pd.DataFrame(), notes

    return pd.concat(frames, ignore_index=True), notes


def search_direct_ats_expanded(
    queries: list[str],
    locations: list[str],
    max_per_query: int = 20,
    pause_seconds: float = 1.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Searches direct career portals (Greenhouse, Lever, Ashby, Workday) via DDGS
    and keeps only URLs matching known ATS domains."""
    if DDGS is None:
        return pd.DataFrame(), ["DDGS package is not available."]

    allowed_domains = [d for domains in ATS_SITES.values() for d in domains]
    jobs = []
    notes = []

    try:
        with DDGS() as ddgs:
            for q in queries:
                for loc in locations:
                    ats_query = (
                        f'("{q}") ("{loc}") '
                        f"(site:boards.greenhouse.io OR site:job-boards.greenhouse.io "
                        f"OR site:jobs.lever.co OR site:jobs.ashbyhq.com OR site:myworkdayjobs.com)"
                    )
                    try:
                        results = list(
                            ddgs.text(ats_query, max_results=max_per_query)
                        )
                    except Exception as exc:
                        msg = f"Direct ATS ({q} @ {loc}): {exc}"
                        logger.warning(msg)
                        notes.append(msg)
                        continue

                    for item in results:
                        url = item.get("href", "") or ""
                        if not any(dom in url for dom in allowed_domains):
                            continue

                        platform = "Career Portal"
                        for plat_name, dom_list in ATS_SITES.items():
                            if any(d in url for d in dom_list):
                                platform = plat_name
                                break

                        raw_title = item.get("title", "") or ""
                        title = raw_title.split(" - ")[0].strip()
                        company = (
                            raw_title.split(" - ")[-1].strip()
                            if " - " in raw_title
                            else "Direct Employer"
                        )

                        jobs.append({
                            "site": platform,
                            "title": title,
                            "company": company,
                            "location": loc,
                            "job_url": url,
                            "description": item.get("body", "") or "",
                            "date_posted": "Recent",
                            "query_used": q,
                        })

                    time.sleep(pause_seconds)
    except Exception as exc:
        msg = f"DDGS session error: {exc}"
        logger.warning(msg)
        notes.append(msg)

    return pd.DataFrame(jobs), notes


def merge_and_deduplicate_jobs(df_list):
    """Combines DataFrames and removes duplicate postings based on Company + Title + Location."""
    valid_dfs = [
        df for df in df_list if isinstance(df, pd.DataFrame) and not df.empty
    ]
    if not valid_dfs:
        return pd.DataFrame()

    combined_df = pd.concat(valid_dfs, ignore_index=True)

    for col in ["company", "title", "location", "job_url", "description"]:
        if col not in combined_df.columns:
            combined_df[col] = ""
        else:
            combined_df[col] = combined_df[col].fillna("")

    combined_df["dedup_key"] = (
        combined_df["company"].apply(normalize_text)
        + "_"
        + combined_df["title"].apply(normalize_text)
        + "_"
        + combined_df["location"].apply(normalize_text)
    )

    combined_df["priority"] = combined_df["site"].map(
        lambda x: PLATFORM_PRIORITY.get(x, 99)
    )

    combined_df = combined_df.sort_values(by="priority")
    deduped_df = combined_df.drop_duplicates(subset=["dedup_key"], keep="first")
    deduped_df = deduped_df.drop(
        columns=["dedup_key", "priority"], errors="ignore"
    )

    return deduped_df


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
if "scraper_notes" not in st.session_state:
    st.session_state.scraper_notes = []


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

    STEP 4: KEYWORD GAP AUDIT
    Scan the JD against the master resume across 3 buckets:
- Platforms & Tools
- Languages & Scripting
- Methodologies & Processes
- Inject every missing tool and methodology into technical_skills. Reorder so tools mentioned in the JD appear FIRST.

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
            "Gemini returned an empty response. Try again or shorten the"
            " job description."
        )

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
        .job-block {{ page-break-inside: avoid; margin-bottom: 6px; }}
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

    col_a, col_b, col_c, col_d = st.columns([2.2, 1.6, 1.2, 1])
    with col_a:
        queries_input = st.text_input(
            "Job Titles (comma-separated)",
            value=(
                "Marketing Analyst, Marketing Data Analyst, Business"
                " Intelligence Analyst"
            ),
        )
    with col_b:
        locations_input = st.text_input(
            "Locations (comma-separated)",
            value="United States, New York, NY",
        )
    with col_c:
        selected_timeframe = st.selectbox(
            "Date Posted", options=list(timeframe_map.keys()), index=2
        )
    with col_d:
        results_num = st.number_input(
            "Max Results", min_value=10, max_value=100, value=25
        )

    col_s1, col_s2, col_s3 = st.columns([2.5, 1.3, 1.2])
    with col_s1:
        boards = st.multiselect(
            "Target Platforms",
            ["indeed", "zip_recruiter", "glassdoor", "linkedin"],
            default=["indeed", "zip_recruiter"],
        )
    with col_s2:
        include_direct_ats = st.checkbox(
            "Include Direct Portals (Greenhouse, Lever)", value=True
        )
    with col_s3:
        hide_tracked = st.checkbox("Hide Tracked", value=True)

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
        st.session_state.scraper_notes = []

        queries = parse_csv_terms(queries_input, ["Marketing Analyst"])
        locations = parse_csv_terms(locations_input, ["United States"])
        selected_hours = timeframe_map[selected_timeframe]
        debug_lines = []
        all_notes = []

        with st.spinner(
            f"Searching {len(queries)} title(s) across {len(locations)}"
            " location(s)..."
        ):
            try:
                # 1. Scrape standard platforms using JobSpy if installed
                df_jobspy = pd.DataFrame()
                if JOBSPY_AVAILABLE:
                    df_jobspy, js_notes = scrape_jobspy_multi(
                        queries=queries,
                        locations=locations,
                        boards=boards,
                        hours_old=selected_hours,
                        results_per_query=int(results_num),
                        fetch_li_desc=fetch_li_desc,
                    )
                    all_notes.extend(js_notes)
                else:
                    st.error(
                        "The `python-jobspy` package is not installed. Run `pip"
                        " install python-jobspy` or add it to"
                        " `requirements.txt`."
                    )
                debug_lines.append(f"JobSpy raw results: {len(df_jobspy)}")

                # 2. Scrape direct ATS portals
                df_ats = pd.DataFrame()
                if include_direct_ats:
                    df_ats, ats_notes = search_direct_ats_expanded(
                        queries=queries,
                        locations=locations,
                        max_per_query=int(results_num),
                    )
                    all_notes.extend(ats_notes)
                debug_lines.append(f"Direct ATS raw results: {len(df_ats)}")

                # 3. Merge and deduplicate current search results
                final_jobs_df = merge_and_deduplicate_jobs([df_ats, df_jobspy])
                debug_lines.append(f"After dedupe: {len(final_jobs_df)}")

                # 4. Optionally filter out jobs already saved in Supabase tracker
                if hide_tracked and not final_jobs_df.empty:
                    tracked_apps = fetch_all_applications_supabase()
                    if not tracked_apps.empty:
                        tracked_keys = set(
                            tracked_apps["company"].apply(normalize_text)
                            + "_"
                            + tracked_apps["title"].apply(normalize_text)
                        )

                        final_jobs_df["check_key"] = (
                            final_jobs_df["company"].apply(normalize_text)
                            + "_"
                            + final_jobs_df["title"].apply(normalize_text)
                        )

                        final_jobs_df = final_jobs_df[
                            ~final_jobs_df["check_key"].isin(tracked_keys)
                        ]
                        final_jobs_df = final_jobs_df.drop(
                            columns=["check_key"]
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
            except Exception as err:
                debug_lines.append(f"Scraper error: {err}")
                st.error(f"Error executing scraper: {err}")

        st.session_state.search_debug = " · ".join(debug_lines)
        st.session_state.scraper_notes = all_notes

    if st.session_state.search_debug:
        st.caption(f"🛠️ {st.session_state.search_debug}")

    if st.session_state.scraper_notes:
        with st.expander("⚠️ Scraper Warnings / Rate-Limit Notes"):
            for note in st.session_state.scraper_notes:
                st.write(f"- {note}")

    # Render results table
    if "jobs_df" in st.session_state and not st.session_state.jobs_df.empty:
        df = st.session_state.jobs_df

        st.caption(
            "💡 **Tip:** Click the **Apply ↗️** link to view the job, or click"
            " anywhere on a row to select and import it."
        )

        event = st.dataframe(
            df[[
                "site",
                "title",
                "company",
                "location",
                "date_posted",
                "job_url",
            ]],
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
                    selected_row.get("description", "No description available.")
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