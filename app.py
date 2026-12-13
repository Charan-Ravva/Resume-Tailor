import hmac
import html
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
from jobspy import scrape_jobs
from pydantic import BaseModel, ValidationError
from supabase import Client, create_client
from xhtml2pdf import pisa

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

st.set_page_config(
    page_title="AI Resume Tailor & Job Tracker", page_icon="🎯", layout="wide"
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("resume_tailor")

# ======================================================================
# CONFIG
# ======================================================================
LOCAL_TZ = "America/New_York"
STATUSES = ["Saved", "Tailored", "Applied", "Interviewing", "Offer", "Rejected"]
APPLIED_STATUSES = ["Applied", "Interviewing", "Offer", "Rejected"]
MAX_JD_CHARS = 12000

GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
SUPABASE_URL = st.secrets.get("SUPABASE_URL", "")
SUPABASE_KEY = st.secrets.get("SUPABASE_KEY", "")
APP_PASSWORD = st.secrets.get("APP_PASSWORD", "")  # optional: enables login gate

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(api_version="v1beta"),
)


@st.cache_resource
def get_supabase_client() -> Client:
    if not SUPABASE_URL or not SUPABASE_KEY:
        return None
    return create_client(SUPABASE_URL, SUPABASE_KEY)


supabase_client = get_supabase_client()


# ======================================================================
# AUTH GATE (set APP_PASSWORD in secrets to enable)
# ======================================================================
def require_login():
    if not APP_PASSWORD or st.session_state.get("authed"):
        return
    st.title("🔐 Sign in")
    pw = st.text_input("Password", type="password")
    if pw:
        if hmac.compare_digest(pw, APP_PASSWORD):
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()


require_login()


# ======================================================================
# SESSION STATE
# ======================================================================
for key, default in {
    "selected_jd": "",
    "selected_company": "",
    "selected_title": "",
    "selected_location": "",
    "selected_job_url": "",
    "master_text": "",
    "master_name": "",
    "tailor_out": None,
}.items():
    st.session_state.setdefault(key, default)


# ======================================================================
# SIDEBAR: PROFILE, MODEL, HEALTH
# ======================================================================
with st.sidebar:
    st.title("⚙️ Settings")
    st.subheader("Candidate Profile")
    p_name = st.text_input("Full name", "Sri Charan Ravva")
    p_email = st.text_input("Email", "Sricharan.ravva07@gmail.com")
    p_phone = st.text_input("Phone", "616-439-0213")
    p_loc = st.text_input("Location", "New York, USA")
    p_link = st.text_input("LinkedIn", "www.linkedin.com/in/charanravva")
    PROFILE = {
        "name": p_name, "email": p_email, "phone": p_phone,
        "location": p_loc, "linkedin": p_link,
    }
    st.subheader("AI Model")
    MODEL = st.selectbox(
        "Gemini model", ["gemini-2.5-flash", "gemini-2.5-pro"],
        help="Flash is faster/cheaper. Pro is higher quality.",
    )
    st.subheader("System Status")
    st.caption(f"{'🟢' if GEMINI_API_KEY else '🔴'} Gemini API key")
    st.caption(f"{'🟢' if supabase_client else '🔴'} Supabase connection")
    st.caption(f"{'🟢' if APP_PASSWORD else '🟡'} Login gate")


# ======================================================================
# SUPABASE HELPERS
# ======================================================================
@st.cache_data(ttl=60)
def fetch_all_applications_supabase():
    """Fetches all applications in pages to bypass the 1,000-row limit."""
    if not supabase_client:
        return pd.DataFrame()
    rows, start, page = [], 0, 1000
    while True:
        res = (
            supabase_client.table("applications")
            .select("*")
            .order("created_at", desc=True)
            .range(start, start + page - 1)
            .execute()
        )
        batch = res.data or []
        rows.extend(batch)
        if len(batch) < page:
            break
        start += page
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def make_job_id(company, title):
    c = re.sub(r"_+", "_", re.sub(r"[^a-zA-Z0-9]", "_", (company or "company").strip().lower())).strip("_")
    t = re.sub(r"_+", "_", re.sub(r"[^a-zA-Z0-9]", "_", (title or "role").strip().lower())).strip("_")
    return f"{c}_{t}"


def save_application_supabase(
    job_id, company, title, location, job_url, ats_score, status, notes,
    pdf_bytes=None,
):
    """Inserts a record (and PDF if given). Existing records keep their
    status/notes/applied_at; only PDF, ATS score and URL are refreshed."""
    if not supabase_client:
        return False

    pdf_filename = None
    if pdf_bytes:
        pdf_filename = f"{job_id}.pdf"
        try:
            supabase_client.storage.from_("resumes").upload(
                path=pdf_filename,
                file=pdf_bytes,
                file_options={"content-type": "application/pdf", "upsert": "true"},
            )
        except Exception as e:
            log.warning("PDF upload issue: %s", e)
            st.warning(f"Note on PDF Storage upload: {e}")

    existing = (
        supabase_client.table("applications").select("job_id")
        .eq("job_id", job_id).execute().data
    )
    if existing:
        upd = {"job_url": job_url}
        if pdf_filename:
            upd.update({"pdf_path": pdf_filename, "ats_score": str(ats_score)})
        supabase_client.table("applications").update(upd).eq("job_id", job_id).execute()
    else:
        supabase_client.table("applications").insert({
            "job_id": job_id, "company": company, "title": title,
            "location": location, "job_url": job_url,
            "ats_score": str(ats_score), "status": status, "notes": notes,
            "pdf_path": pdf_filename,
        }).execute()

    fetch_all_applications_supabase.clear()
    return True


def update_application_status_supabase(job_id, status, notes=None):
    """Stamps applied_at the first time a job leaves Saved/Tailored."""
    if not supabase_client:
        return
    payload = {"status": status}
    if notes is not None:
        payload["notes"] = notes
    try:
        if status in ("Saved", "Tailored"):
            payload["applied_at"] = None
        else:
            row = (
                supabase_client.table("applications").select("applied_at")
                .eq("job_id", job_id).execute().data
            )
            if row and not row[0].get("applied_at"):
                payload["applied_at"] = datetime.now(timezone.utc).isoformat()
        supabase_client.table("applications").update(payload).eq("job_id", job_id).execute()
    except Exception as e:
        log.warning("applied_at column missing? %s", e)
        payload.pop("applied_at", None)
        supabase_client.table("applications").update(payload).eq("job_id", job_id).execute()
    fetch_all_applications_supabase.clear()


def download_pdf_from_supabase(pdf_filename):
    if not supabase_client or not pdf_filename:
        return None
    try:
        return supabase_client.storage.from_("resumes").download(pdf_filename)
    except Exception as e:
        st.error(f"Error fetching PDF from storage: {e}")
        return None


def delete_application_supabase(job_id, pdf_filename):
    if not supabase_client:
        return
    supabase_client.table("applications").delete().eq("job_id", job_id).execute()
    if pdf_filename:
        try:
            supabase_client.storage.from_("resumes").remove([pdf_filename])
        except Exception:
            pass
    fetch_all_applications_supabase.clear()


def prepare_dashboard_df(df):
    df = df.copy()
    for col in ["job_url", "notes", "pdf_path", "location", "ats_score"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce").dt.tz_convert(LOCAL_TZ)
    if "applied_at" not in df.columns:
        df["applied_at"] = pd.NaT
    df["applied_at"] = pd.to_datetime(df["applied_at"], utc=True, errors="coerce").dt.tz_convert(LOCAL_TZ)
    legacy = df["status"].isin(APPLIED_STATUSES) & df["applied_at"].isna()
    df.loc[legacy, "applied_at"] = df.loc[legacy, "created_at"]
    df["created_day"] = df["created_at"].dt.normalize().dt.tz_localize(None)
    df["applied_day"] = df["applied_at"].dt.normalize().dt.tz_localize(None)
    df["ats_num"] = pd.to_numeric(df["ats_score"].astype(str).str.rstrip("%"), errors="coerce")
    return df


# ======================================================================
# SEARCH HELPERS
# ======================================================================
def normalize_text(text):
    return re.sub(r"[^a-zA-Z0-9]", "", text.lower()) if isinstance(text, str) else ""


def search_direct_ats(job_title, location="United States", max_results=20):
    q = (
        f'("{job_title}") ("{location}") (site:boards.greenhouse.io OR site:jobs.lever.co'
        " OR site:jobs.ashbyhq.com OR site:myworkdayjobs.com)"
    )
    platforms = {"greenhouse.io": "Greenhouse", "lever.co": "Lever",
                 "ashbyhq.com": "Ashby", "myworkdayjobs.com": "Workday"}
    jobs = []
    try:
        with DDGS() as ddgs:
            for item in list(ddgs.text(q, max_results=max_results)):
                url = item.get("href", "")
                title = item.get("title", "")
                jobs.append({
                    "site": next((v for k, v in platforms.items() if k in url), "Career Portal"),
                    "title": title.split(" - ")[0],
                    "company": title.split(" - ")[-1] if " - " in title else "Direct Employer",
                    "location": location, "job_url": url,
                    "description": item.get("body", ""), "date_posted": "Recent",
                })
    except Exception as e:
        log.warning("Direct ATS search failed: %s", e)
    return pd.DataFrame(jobs)


def merge_and_deduplicate_jobs(df_list):
    valid = [d for d in df_list if isinstance(d, pd.DataFrame) and not d.empty]
    if not valid:
        return pd.DataFrame()
    df = pd.concat(valid, ignore_index=True)
    df["dedup_key"] = df["company"].apply(normalize_text) + "_" + df["title"].apply(normalize_text)
    prio = {"Greenhouse": 1, "Lever": 2, "Ashby": 3, "Workday": 4,
            "linkedin": 5, "indeed": 6, "zip_recruiter": 7, "glassdoor": 8}
    df["priority"] = df["site"].map(lambda x: prio.get(x, 99))
    df = df.sort_values("priority").drop_duplicates("dedup_key", keep="first")
    return df.drop(columns=["dedup_key", "priority"], errors="ignore")


@st.cache_data(ttl=900, show_spinner=False)
def run_search(term, loc, boards, n, hours, direct):
    """Cached for 15 min so repeat searches don't re-hit the job boards."""
    frames = []
    if boards:
        frames.append(scrape_jobs(
            site_name=list(boards), search_term=term, location=loc,
            results_wanted=n, hours_old=hours, country_indeed="USA",
            linkedin_fetch_description=True,
        ))
    if direct:
        frames.append(search_direct_ats(term, loc, n))
    return merge_and_deduplicate_jobs(list(reversed(frames)))


# ======================================================================
# RESUME TAILOR (Gemini + validation + PDF)
# ======================================================================
class Contact(BaseModel):
    email: str = ""
    phone: str = ""
    location: str = ""
    linkedin: str = ""


class Job(BaseModel):
    company: str = ""
    role: str = ""
    date: str = ""
    location: str = ""
    bullets: list[str] = []


class Edu(BaseModel):
    degree: str = ""
    school: str = ""
    date: str = ""


class ResumeOut(BaseModel):
    name: str = ""
    contact: Contact = Contact()
    summary: str = ""
    technical_skills: dict[str, list[str]] = {}
    professional_experience: list[Job] = []
    education: list[Edu] = []
    estimated_ats_score: str = "N/A"
    added_keywords: list[str] = []
    missing_keywords: list[str] = []
    explanation: str = ""


def call_gemini(prompt, json_mode=True, retries=3):
    """Gemini call with exponential backoff and empty-response handling."""
    last_err = None
    for attempt in range(retries):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json" if json_mode else "text/plain",
                    temperature=0.0 if json_mode else 0.4,
                ),
            )
            if r.text:
                return r.text.strip()
            last_err = ValueError("Gemini returned an empty response.")
        except Exception as e:
            last_err = e
            log.warning("Gemini attempt %s failed: %s", attempt + 1, e)
        time.sleep(2 ** attempt)
    raise last_err


def extract_text_from_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    return "\n".join(p.extract_text() or "" for p in reader.pages).strip()


def tailor_resume(resume_text, jd):
    jd = jd[:MAX_JD_CHARS]
    prompt = f"""
You are an expert technical recruiter.
Analyze this candidate's resume:
{resume_text}
Optimize it against this Job Description:
{jd}
CANDIDATE INFO:
- Name: {PROFILE['name']}
- Email: {PROFILE['email']}
- Phone: {PROFILE['phone']}
- Location: {PROFILE['location']}
- LinkedIn: {PROFILE['linkedin']}

INTEGRITY RULES (highest priority):
- NEVER invent employers, job titles, employment dates, degrees, schools or certifications. Copy these exactly from the resume.
- New bullets must be realistic extensions of the candidate's real experience.

STEP 1: Identify the 3 to 5 core themes / highest-priority keywords in the JD.

2. Comprehensive Keyword Gap Audit & Integration:

Categorical Gap Scan: Perform an internal scan comparing the JD against the master resume across four distinct buckets:

Platforms & Tools: (e.g., Marketo, Databricks, Postman, Adobe Analytics, SFMC).

Languages & Scripting: (e.g., HTML, CSS, JavaScript, AMPScript, SQL, Python).

Methodologies & Processes: (e.g., QA Testing, Data Signal Activation, Lead Scoring, Campaign Lifecycle).

Domain Terminology: (e.g., Pipeline Velocity, Multi-touch Attribution, MQL-to-SQL Conversion).

Technical Skills Section Injection: Every missing tool, language, or platform identified in the scan must be added to the appropriate line in the Technical Skills section.

Contextual Experience Weaving: Do not leave missing keywords solely in the skills section. Seamlessly weave each missing tool or methodology into relevant bullet points in the Professional Experience section using real contextual tasks.

3. Bullet Point Enhancement & Quality Control:

NEVER tack JD category titles or headers onto the ends of bullet points (e.g., DO NOT write "...supporting Marketing Operations Support" or "...enhancing Marketing Tech Stack Management").

Weave action verbs, technical tools, and processes naturally into the body of every sentence.

Maintain a strict Action Verb + Context + Technical Tool + Metric/Outcome structure for every bullet point.

STEP 5: Rewrite the summary (4–5 sentences max) to directly reflect the target role's core responsibilities and exact title. No LaTeX symbols.

Return ONE JSON object with exactly this schema:
{{
  "name": "{PROFILE['name']}",
  "contact": {{"email": "", "phone": "", "location": "", "linkedin": ""}},
  "summary": "",
  "technical_skills": {{"Category Name": ["Skill 1", "Skill 2"]}},
  "professional_experience": [{{"company": "", "role": "", "date": "", "location": "", "bullets": [""]}}],
  "education": [{{"degree": "", "school": "", "date": ""}}],
  "estimated_ats_score": "95%",
  "added_keywords": [""],
  "missing_keywords": [""],
  "explanation": "Brief explanation of updates."
}}
"""
    raw = call_gemini(prompt)
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        return ResumeOut(**json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"Model returned malformed resume data: {e}")


def generate_cover_letter(resume_text, jd, company, title):
    prompt = f"""
Write a concise, professional cover letter (3 short paragraphs, under 250 words) for
{PROFILE['name']} applying to the "{title}" role at {company}.
Use ONLY facts supported by the resume. Do not invent achievements or numbers.
Plain text, no markdown, no placeholders in brackets. Sign off with the candidate's name.

RESUME:
{resume_text}

JOB DESCRIPTION:
{jd[:MAX_JD_CHARS]}
"""
    return call_gemini(prompt, json_mode=False)


def create_pdf(d: ResumeOut):
    """Builds the resume PDF. All model output is HTML-escaped."""
    e = html.escape
    c = d.contact
    linkedin_raw = PROFILE["linkedin"].strip() if "linkedin.com" in PROFILE["linkedin"].lower() else "www.linkedin.com/in/charanravva"
    linkedin_url = linkedin_raw if linkedin_raw.startswith("http") else f"https://{linkedin_raw}"
    linkedin_html = f'<a href="{e(linkedin_url)}">LinkedIn</a>'

    skills_html = "".join(
        f'<p style="margin:2px 0;font-size:10pt;"><strong>{e(cat)}:</strong> {e(", ".join(sk))}</p>'
        for cat, sk in d.technical_skills.items()
    )

    exp_html = ""
    for j in d.professional_experience:
        bullets = "".join(
            f"<li style='margin-bottom:2px;font-size:9.5pt;'>{e(b)}</li>" for b in j.bullets
        )
        exp_html += f"""
        <div class="job-block">
          <table style="width:100%;margin-top:4px;margin-bottom:2px;" cellpadding="0" cellspacing="0">
            <tr style="-pdf-keep-with-next:true;">
              <td style="font-weight:bold;font-size:10pt;width:60%;">{e(j.role)}, {e(j.company)}</td>
              <td style="text-align:right;font-style:italic;font-size:10pt;width:40%;">{e(j.date)} | {e(j.location)}</td>
            </tr>
          </table>
          <ul style="margin-top:2px;margin-bottom:6px;padding-left:18px;">{bullets}</ul>
        </div>"""

    edu_html = "".join(f"""
        <div style="page-break-inside:avoid;">
          <table style="width:100%;margin-top:4px;" cellpadding="0" cellspacing="0">
            <tr><td style="font-weight:bold;font-size:10pt;width:70%;">{e(ed.degree)}</td>
                <td style="text-align:right;font-style:italic;font-size:10pt;width:30%;">{e(ed.date)}</td></tr>
            <tr><td style="font-size:10pt;font-style:italic;" colspan="2">{e(ed.school)}</td></tr>
          </table>
        </div>""" for ed in d.education)

    page = f"""
    <!DOCTYPE html><html><head><style>
      @page {{ size: letter; margin: 0.4in; }}
      body {{ font-family: calibri; color:#111; text-align:justify; line-height:1.25; font-size:9pt; }}
      .name {{ text-align:center; font-size:16pt; font-weight:bold; margin-bottom:2px; }}
      .contact {{ text-align:center; font-size:9.5pt; margin-bottom:10px; }}
      .contact a {{ color:#0066CC; text-decoration:underline; }}
      .section-title {{ font-size:11pt; font-weight:bold; text-transform:uppercase;
          border-bottom:1px solid #222; margin-top:8px; margin-bottom:4px; padding-bottom:1px;
          page-break-after:avoid; -pdf-keep-with-next:true; }}
      .summary {{ font-size:9.5pt; text-align:justify; margin-bottom:6px; }}
      .job-block {{ margin-bottom:6px; }}
      .job-block li {{ page-break-inside:avoid; }}
    </style></head><body>
      <div class="name">{e(d.name or PROFILE['name'])}</div>
      <div class="contact">{e(c.email)} | {e(c.phone)} | {e(c.location)} | {linkedin_html}</div>
      <div class="section-title">Summary</div><div class="summary">{e(d.summary)}</div>
      <div class="section-title">Technical Skills</div>{skills_html}
      <div class="section-title">Professional Experience</div>{exp_html}
      <div class="section-title">Education</div>{edu_html}
    </body></html>"""

    out = io.BytesIO()
    status = pisa.CreatePDF(page, dest=out)
    if status.err:
        return None
    out.seek(0)
    return out


# ======================================================================
# UI
# ======================================================================
st.title("🎯 AI Resume Tailor & Job Tracker")
tab1, tab2, tab3 = st.tabs(["🔍 Job Scraper", "🎯 Resume Tailor", "📊 Tracker Dashboard"])

# ----------------------------------------------------------------------
# TAB 1: JOB SCRAPER
# ----------------------------------------------------------------------
with tab1:
    st.header("Find Job Postings")
    timeframes = {"Last 24 Hours": 24, "Last 3 Days": 72, "Last 1 Week": 168, "Last 1 Month": 720}

    c1, c2, c3, c4 = st.columns([2, 1.5, 1.5, 1])
    search_term = c1.text_input("Job Title Query", "Marketing Analyst")
    location = c2.text_input("Location", "United States")
    tf = c3.selectbox("Date Posted", list(timeframes.keys()), index=0)
    results_num = c4.number_input("Max Results", 10, 100, 25)

    c5, c6, c7 = st.columns([2.5, 2, 1.5])
    boards = c5.multiselect(
        "Target Platforms", ["linkedin", "indeed", "zip_recruiter", "glassdoor"],
        default=["linkedin", "indeed"],
    )
    exclude_words = c6.text_input(
        "Exclude titles containing", placeholder="senior, director, intern",
        help="Comma-separated words to filter out",
    )
    include_direct = c7.checkbox("Direct portals (Greenhouse, Lever…)", value=True)

    if st.button("Search Fresh Postings", type="primary"):
        with st.spinner(f"Scraping listings from the {tf.lower()}..."):
            try:
                jobs = run_search(
                    search_term, location, tuple(boards), int(results_num),
                    timeframes[tf], include_direct,
                )
                if not jobs.empty:
                    jobs = jobs.copy()
                    jobs["description"] = jobs.get("description", "").fillna("")
                    jobs["date_posted"] = jobs["date_posted"].astype(str)

                    tracked = fetch_all_applications_supabase()
                    if not tracked.empty:
                        keys = set(tracked["company"].apply(normalize_text) + "_" + tracked["title"].apply(normalize_text))
                        jobs["_k"] = jobs["company"].apply(normalize_text) + "_" + jobs["title"].apply(normalize_text)
                        jobs = jobs[~jobs["_k"].isin(keys)].drop(columns="_k")

                    bad = [w.strip().lower() for w in exclude_words.split(",") if w.strip()]
                    if bad:
                        pat = "|".join(re.escape(w) for w in bad)
                        jobs = jobs[~jobs["title"].str.lower().str.contains(pat, na=False)]

                if not jobs.empty:
                    st.session_state.jobs_df = jobs.reset_index(drop=True)
                    st.success(f"Found {len(jobs)} fresh, untracked jobs!")
                else:
                    st.session_state.pop("jobs_df", None)
                    st.warning("No new untracked jobs matched your criteria.")
            except Exception as err:
                log.exception("scrape failed")
                st.error(f"Error executing scraper: {err}")

    if "jobs_df" in st.session_state and not st.session_state.jobs_df.empty:
        df = st.session_state.jobs_df
        st.caption("💡 Select one or more rows. Save them to your tracker, or import one into the Resume Tailor.")

        event = st.dataframe(
            df[["site", "title", "company", "location", "date_posted", "job_url"]],
            column_config={
                "job_url": st.column_config.LinkColumn("Apply", display_text="Apply ↗️"),
                "site": "Platform", "title": "Job Title", "company": "Company",
                "location": "Location", "date_posted": "Posted",
            },
            on_select="rerun", selection_mode="multi-row",
            use_container_width=True, hide_index=True,
        )
        sel = event.selection.get("rows", [])

        d1, d2 = st.columns([3, 1])
        d2.download_button(
            "⬇️ Export results (CSV)", df.drop(columns=["description"], errors="ignore").to_csv(index=False),
            "job_results.csv", "text/csv", use_container_width=True,
        )

        if sel:
            chosen = df.iloc[sel]
            st.markdown("---")
            a1, a2 = st.columns(2)
            if a1.button(f"💾 Save {len(sel)} job(s) to tracker", use_container_width=True):
                for _, r in chosen.iterrows():
                    save_application_supabase(
                        make_job_id(r["company"], r["title"]), r["company"], r["title"],
                        r.get("location", ""), r.get("job_url", ""), "N/A", "Saved", "",
                    )
                st.toast(f"Saved {len(sel)} job(s) as 'Saved'.", icon="💾")

            if len(sel) == 1:
                row = chosen.iloc[0]
                if a2.button("➡️ Import into Resume Tailor", type="primary", use_container_width=True):
                    st.session_state.selected_jd = str(row.get("description") or "")
                    st.session_state.selected_company = str(row.get("company") or "")
                    st.session_state.selected_title = str(row.get("title") or "")
                    st.session_state.selected_location = str(row.get("location") or "")
                    st.session_state.selected_job_url = str(row.get("job_url") or "")
                    st.toast("Imported! Switch to the Resume Tailor tab.", icon="🎯")
                with st.expander("Preview Job Description"):
                    st.write(row.get("description") or "No description available.")
            else:
                a2.caption("Select a single row to import it into the Tailor.")
        else:
            st.info("👆 Click on job rows above to select them.")

# ----------------------------------------------------------------------
# TAB 2: RESUME TAILOR
# ----------------------------------------------------------------------
with tab2:
    st.header("🎯 AI Resume Tailor")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Your Master Resume")
        up = st.file_uploader("Upload PDF", type=["pdf"])
        if up is not None and up.name != st.session_state.master_name:
            try:
                txt = extract_text_from_pdf(up)
                if len(txt) < 200:
                    st.error("Could not read enough text. Is this a scanned/image PDF?")
                else:
                    st.session_state.master_text = txt
                    st.session_state.master_name = up.name
            except Exception as e:
                st.error(f"Could not read PDF: {e}")
        if st.session_state.master_text:
            st.success(f"✅ Using **{st.session_state.master_name}** ({len(st.session_state.master_text):,} chars). It stays loaded across jobs.")
            if st.button("Clear resume"):
                st.session_state.master_text = ""
                st.session_state.master_name = ""
                st.rerun()

    with col2:
        st.subheader("2. Target Job Details")
        company_name = st.text_input("Company Name", st.session_state.selected_company,
                                     placeholder="e.g., Intuit, Google, PepsiCo")
        role_title = st.text_input("Role Title", st.session_state.selected_title,
                                   placeholder="e.g., Marketing Analyst")
        job_description = st.text_area("Paste Job Description Here", st.session_state.selected_jd, height=180)
        if len(job_description) > MAX_JD_CHARS:
            st.caption(f"⚠️ JD is long; only the first {MAX_JD_CHARS:,} characters will be used.")
        want_cover = st.checkbox("Also generate a cover letter", value=False)

    if st.button("Tailor My Resume", type="primary", use_container_width=True):
        if not (st.session_state.master_text and job_description.strip()):
            st.warning("Upload a resume and provide a job description first.")
        elif not GEMINI_API_KEY:
            st.error("GEMINI_API_KEY is missing in secrets.")
        else:
            with st.spinner("Tailoring your resume..."):
                try:
                    data = tailor_resume(st.session_state.master_text, job_description)
                    pdf_buf = create_pdf(data)
                    if not pdf_buf:
                        st.error("PDF rendering failed on the generated content.")
                    else:
                        cover = None
                        if want_cover:
                            cover = generate_cover_letter(
                                st.session_state.master_text, job_description,
                                company_name or "the company", role_title or "the role",
                            )
                        title = role_title or "Target Role"
                        job_id = make_job_id(company_name, title)
                        saved = save_application_supabase(
                            job_id, company_name or "Target Company", title,
                            st.session_state.selected_location or "USA",
                            st.session_state.selected_job_url, data.estimated_ats_score,
                            "Tailored", data.explanation, pdf_buf.getvalue(),
                        )
                        slug = re.sub(r"_+", "_", re.sub(r"[^a-zA-Z0-9]", "_", (company_name or "company").lower())).strip("_")
                        st.session_state.tailor_out = {
                            "data": data, "pdf": pdf_buf.getvalue(), "cover": cover,
                            "job_id": job_id, "saved": saved,
                            "filename": f"{PROFILE['name'].replace(' ', '_')}_{slug}.pdf",
                        }
                except Exception as e:
                    log.exception("tailor failed")
                    st.error(f"Something went wrong: {e}")

    # Results persist across reruns (download clicks no longer wipe them)
    out = st.session_state.tailor_out
    if out:
        data = out["data"]
        st.divider()
        st.success("Resume tailored and saved to your tracker!" if out["saved"] else "Resume tailored (tracker not connected).")
        m1, m2 = st.columns([1, 3])
        m1.metric("AI-Estimated ATS Match", data.estimated_ats_score,
                  help="A model estimate, not a real ATS result.")
        m2.info(f"**Optimization summary:** {data.explanation}")

        k1, k2 = st.columns(2)
        with k1.expander("✅ Keywords integrated"):
            st.write(", ".join(data.added_keywords) or "None")
        with k2.expander("❌ Keywords not covered"):
            st.write(", ".join(data.missing_keywords) or "None")

        with st.expander("👀 Preview tailored content"):
            st.markdown(f"**Summary:** {data.summary}")
            for j in data.professional_experience:
                st.markdown(f"**{j.role}, {j.company}** ({j.date})")
                for b in j.bullets:
                    st.markdown(f"- {b}")
            st.caption("⚠️ Review new bullets and metrics. Make sure every claim is true before you send it.")

        b1, b2, b3 = st.columns(3)
        b1.download_button("⬇️ Download Resume (.pdf)", out["pdf"], out["filename"],
                           "application/pdf", type="primary", use_container_width=True)
        if out["cover"]:
            b2.download_button("⬇️ Download Cover Letter (.txt)", out["cover"],
                               out["filename"].replace(".pdf", "_cover_letter.txt"),
                               "text/plain", use_container_width=True)
        if b3.button("✅ Mark as Applied", use_container_width=True):
            update_application_status_supabase(out["job_id"], "Applied")
            st.toast("Marked as applied!", icon="🚀")

        if out["cover"]:
            with st.expander("📝 Cover letter"):
                st.write(out["cover"])

# ----------------------------------------------------------------------
# TAB 3: DASHBOARD
# ----------------------------------------------------------------------
with tab3:
    st.header("📊 Application Tracker Dashboard")
    raw = fetch_all_applications_supabase()

    if raw.empty:
        st.info("No applications tracked yet. Save a job or tailor a resume to get started.")
    else:
        apps = prepare_dashboard_df(raw)
        now = pd.Timestamp.now(tz=LOCAL_TZ)
        today = pd.Timestamp(now.date())
        yday = today - pd.Timedelta(days=1)
        applied = apps[apps["status"].isin(APPLIED_STATUSES)]

        def cnt(series, a, b):
            return int(((series >= a) & (series <= b)).sum())

        a_today = cnt(applied["applied_day"], today, today)
        a_yday = cnt(applied["applied_day"], yday, yday)
        l7 = cnt(applied["applied_day"], today - pd.Timedelta(days=6), today)
        p7 = cnt(applied["applied_day"], today - pd.Timedelta(days=13), today - pd.Timedelta(days=7))

        days_set = set(applied["applied_day"].dropna())
        cur = today if today in days_set else yday
        streak = 0
        while cur in days_set:
            streak += 1
            cur -= pd.Timedelta(days=1)

        st.subheader(f"🔥 Today · {now.strftime('%A, %b %d')}")
        t1, t2, t3c, t4 = st.columns([1.2, 1.2, 1.2, 1.6])
        goal = t4.number_input("Daily goal", 1, 200, 10, key="daily_goal")
        t1.metric("Applied Today", a_today, delta=a_today - a_yday, help="vs. yesterday")
        t2.metric("Last 7 Days", l7, delta=l7 - p7, help="vs. previous 7 days")
        t3c.metric("Streak 🔥", f"{streak} day{'s' if streak != 1 else ''}")
        st.progress(min(a_today / goal, 1.0),
                    text=f"{a_today} / {goal} applications today" + (" 🎉 Goal hit!" if a_today >= goal else ""))
        st.divider()

        total, n_app = len(apps), len(applied)
        n_int = int(apps["status"].isin(["Interviewing", "Offer"]).sum())
        n_off = int((apps["status"] == "Offer").sum())
        n_back = int(apps["status"].isin(["Saved", "Tailored"]).sum())
        avg_ats = apps["ats_num"].mean()

        k = st.columns(6)
        k[0].metric("Total Tracked", total)
        k[1].metric("To Apply 📥", n_back, help="Saved or tailored, not yet applied")
        k[2].metric("Applied", n_app)
        k[3].metric("Interview Rate", f"{n_int / n_app * 100:.1f}%" if n_app else "—")
        k[4].metric("Offers 🍾", n_off)
        k[5].metric("Avg ATS", f"{avg_ats:.1f}%" if pd.notna(avg_ats) else "N/A")

        # Follow-up radar
        fu_days = st.slider("Follow-up reminder after (days)", 3, 21, 7)
        stale = apps[(apps["status"] == "Applied") & (apps["applied_day"] <= today - pd.Timedelta(days=fu_days))].copy()
        if not stale.empty:
            stale["days_waiting"] = (today - stale["applied_day"]).dt.days
            with st.expander(f"⏰ {len(stale)} application(s) need a follow-up", expanded=True):
                st.dataframe(
                    stale.sort_values("days_waiting", ascending=False)[["company", "title", "days_waiting", "job_url"]],
                    column_config={
                        "days_waiting": "Days waiting",
                        "job_url": st.column_config.LinkColumn("Job", display_text="View ↗️"),
                    },
                    hide_index=True, use_container_width=True,
                )
        st.divider()

        # Charts
        rng = st.radio("Chart range", ["7 days", "14 days", "30 days", "90 days", "All time"], index=2, horizontal=True)
        start = apps["created_day"].min() if rng == "All time" else today - pd.Timedelta(days=int(rng.split()[0]) - 1)
        days = pd.date_range(start, today, freq="D")
        tail_d = apps.groupby("created_day").size().reindex(days, fill_value=0)
        app_d = applied.groupby("applied_day").size().reindex(days, fill_value=0)
        long = pd.DataFrame({
            "Day": list(days) * 2,
            "Type": ["Tracked"] * len(days) + ["Applied"] * len(days),
            "Count": list(tail_d.values) + list(app_d.values),
        })

        ca, cb = st.columns(2)
        with ca:
            st.markdown("##### 📅 Daily Activity")
            st.altair_chart(
                alt.Chart(long).mark_bar().encode(
                    x=alt.X("Day:T", title=None, axis=alt.Axis(format="%b %d")),
                    y=alt.Y("Count:Q", title=None),
                    color=alt.Color("Type:N", legend=alt.Legend(orient="top")),
                    tooltip=["Day:T", "Type:N", "Count:Q"],
                ).properties(height=260),
                use_container_width=True,
            )
        with cb:
            st.markdown("##### 📈 Cumulative Applications")
            if applied.empty:
                st.caption("Nothing marked as Applied yet.")
            else:
                full = pd.date_range(applied["applied_day"].min(), today, freq="D")
                st.line_chart(applied.groupby("applied_day").size().reindex(full, fill_value=0).cumsum(), height=260)

        cc, cd, ce = st.columns([1.2, 1, 1])
        with cc:
            st.markdown("##### 🪜 Pipeline Funnel")
            for label, v in [("Tracked", total), ("Applied", n_app), ("Interviewing / Offer", n_int), ("Offer", n_off)]:
                st.progress(v / total if total else 0, text=f"{label}: {v}")
        with cd:
            st.markdown("##### 🏷️ Status Breakdown")
            sc = apps["status"].value_counts().reindex(STATUSES, fill_value=0).rename_axis("Status").reset_index(name="Count")
            st.altair_chart(
                alt.Chart(sc).mark_bar().encode(
                    x=alt.X("Status:N", sort=STATUSES, title=None), y=alt.Y("Count:Q", title=None),
                    color=alt.Color("Status:N", legend=None, sort=STATUSES), tooltip=["Status", "Count"],
                ).properties(height=220),
                use_container_width=True,
            )
        with ce:
            st.markdown("##### 🏢 Top Companies")
            st.bar_chart(apps["company"].value_counts().head(8), horizontal=True, height=220)

        st.divider()

        # Table + bulk edit
        st.subheader("🗂️ All Applications")
        f1, f2, f3 = st.columns([2, 2, 1.5])
        q = f1.text_input("🔎 Search company / title")
        sf = f2.multiselect("Status", STATUSES, default=STATUSES)
        scope = f3.selectbox("Tracked", ["All time", "Today", "Last 7 days", "Last 30 days"])

        view = apps[apps["status"].isin(sf)]
        if q:
            ql = q.lower()
            view = view[view["company"].str.lower().str.contains(ql, na=False) | view["title"].str.lower().str.contains(ql, na=False)]
        sd = {"Today": 0, "Last 7 days": 6, "Last 30 days": 29}
        if scope in sd:
            view = view[view["created_day"] >= today - pd.Timedelta(days=sd[scope])]

        src = view[["job_id", "company", "title", "status", "ats_score", "applied_at", "created_at", "job_url"]].copy()
        src["applied_at"] = src["applied_at"].dt.tz_localize(None)
        src["created_at"] = src["created_at"].dt.tz_localize(None)
        src = src.reset_index(drop=True)

        h1, h2 = st.columns([4, 1])
        h1.caption(f"Showing {len(src)} of {total}. Edit **Status** inline, then Save.")
        h2.download_button("⬇️ Export CSV", src.drop(columns="job_id").to_csv(index=False),
                           "applications.csv", "text/csv", use_container_width=True)

        edited = st.data_editor(
            src,
            column_config={
                "job_id": None, "company": "Company", "title": "Title",
                "status": st.column_config.SelectboxColumn("Status", options=STATUSES, required=True),
                "ats_score": "ATS",
                "applied_at": st.column_config.DatetimeColumn("Applied On", format="D MMM, h:mm a"),
                "created_at": st.column_config.DatetimeColumn("Tracked On", format="D MMM, h:mm a"),
                "job_url": st.column_config.LinkColumn("Job", display_text="View ↗️"),
            },
            disabled=["company", "title", "ats_score", "applied_at", "created_at", "job_url"],
            hide_index=True, use_container_width=True, key="tracker_editor",
        )
        changed = edited[edited["status"] != src["status"]]
        if not changed.empty and st.button(f"💾 Save {len(changed)} status change(s)", type="primary"):
            for _, r in changed.iterrows():
                update_application_status_supabase(r["job_id"], r["status"])
            st.toast(f"Updated {len(changed)} application(s)!", icon="✅")
            st.rerun()

        st.divider()

        # Manager
        st.subheader("📝 Application Manager")
        opts = {f"{r['company']} - {r['title']} ({r['status']})": r["job_id"] for _, r in apps.iterrows()}
        label = st.selectbox("Select an application:", list(opts.keys()))
        app = apps[apps["job_id"] == opts[label]].iloc[0]

        m1, m2 = st.columns([2, 1])
        with m1:
            st.markdown(f"### **{app['title']}** at **{app['company']}**")
            q1, q2 = st.columns(2)
            if app["job_url"]:
                q1.link_button("🔗 Open Job Posting", app["job_url"], use_container_width=True)
            if app["status"] in ("Saved", "Tailored") and q2.button("✅ Mark as Applied", type="primary", use_container_width=True):
                update_application_status_supabase(app["job_id"], "Applied")
                st.toast("Marked as applied!", icon="🚀")
                st.rerun()

            with st.form(f"form_{app['job_id']}"):
                cur_s = app["status"] if app["status"] in STATUSES else "Tailored"
                ns = st.selectbox("Update Status:", STATUSES, index=STATUSES.index(cur_s))
                nn = st.text_area("Notes (recruiter contacts, call dates, follow-ups):", value=app["notes"])
                if st.form_submit_button("💾 Save Status & Notes"):
                    update_application_status_supabase(app["job_id"], ns, nn)
                    st.toast("Saved!", icon="✅")
                    st.rerun()

        with m2:
            st.markdown("#### **Resume File**")
            st.info(f"**ATS Match:** {app['ats_score'] or 'N/A'}")
            if pd.notna(app["applied_at"]):
                st.caption(f"Applied: {app['applied_at'].strftime('%b %d, %Y %I:%M %p')}")
            if app["pdf_path"]:
                pdfb = download_pdf_from_supabase(app["pdf_path"])
                if pdfb:
                    st.download_button("⬇️ Retrieve Saved Resume", pdfb,
                                       f"{PROFILE['name'].replace(' ', '_')}_{app['company']}.pdf",
                                       "application/pdf", use_container_width=True)
            else:
                st.write("No PDF yet. Tailor a resume for this job.")
            st.markdown("---")
            ok = st.checkbox("Confirm delete", key=f"del_{app['job_id']}")
            if st.button("🗑️ Delete Record", disabled=not ok):
                delete_application_supabase(app["job_id"], app["pdf_path"])
                st.toast("Application removed.")
                st.rerun()