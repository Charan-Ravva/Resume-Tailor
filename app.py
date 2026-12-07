
# =====================================================================
# DASHBOARD UPGRADE  (4 drop-in sections)
# Run this SQL once in the Supabase SQL editor first:
#
#   alter table applications add column if not exists applied_at timestamptz;
#
# =====================================================================


# ---------------------------------------------------------------------
# SECTION 1: add to the TOP of your file (imports + constants)
# ---------------------------------------------------------------------
from datetime import datetime, timezone, timedelta
import altair as alt  # ships with Streamlit, no extra install

LOCAL_TZ = "America/New_York"
STATUSES = ["Tailored", "Applied", "Interviewing", "Offer", "Rejected"]
# Anything past "Tailored" means you actually submitted it
APPLIED_STATUSES = ["Applied", "Interviewing", "Offer", "Rejected"]


# ---------------------------------------------------------------------
# SECTION 2: REPLACE save_application_supabase and
# update_application_status_supabase with these versions
# ---------------------------------------------------------------------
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

    try:
        supabase_client.storage.from_("resumes").upload(
            path=pdf_filename,
            file=pdf_bytes,
            file_options={"content-type": "application/pdf", "upsert": "true"},
        )
    except Exception as e:
        st.warning(f"Note on PDF Storage upload: {e}")

    existing = (
        supabase_client.table("applications")
        .select("job_id")
        .eq("job_id", job_id)
        .execute()
        .data
    )

    if existing:
        # Keep status / notes / applied_at intact, refresh the rest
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
    return df


# ---------------------------------------------------------------------
# SECTION 3: REPLACE the entire `with tab3:` block with this
# ---------------------------------------------------------------------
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
                "Daily goal", min_value=1, max_value=200, value=10,
                key="daily_goal",
            )
        t1.metric(
            "Applied Today", applied_today,
            delta=applied_today - applied_yday,
            help="Delta compares to yesterday",
        )
        t2.metric(
            "Last 7 Days", last7, delta=last7 - prev7,
            help="Delta compares to the previous 7 days",
        )
        t3.metric(
            "Streak 🔥", f"{streak} day{'s' if streak != 1 else ''}"
        )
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
        n_interview = int(apps_df["status"].isin(["Interviewing", "Offer"]).sum())
        n_offer = int((apps_df["status"] == "Offer").sum())
        n_backlog = int((apps_df["status"] == "Tailored").sum())
        n_rejected = int((apps_df["status"] == "Rejected").sum())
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
            apps_df.groupby("created_day").size().reindex(all_days, fill_value=0)
        )
        applied_daily = (
            applied_df.groupby("applied_day").size().reindex(all_days, fill_value=0)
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
            cumulative = (
                applied_df.groupby("applied_day").size()
                .reindex(pd.date_range(
                    applied_df["applied_day"].min()
                    if not applied_df.empty else today,
                    today, freq="D",
                ), fill_value=0)
                .cumsum()
            )
            cum_df = cumulative.rename("Total Applied").reset_index()
            cum_df.columns = ["Day", "Total Applied"]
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
                apps_df["status"].value_counts()
                .reindex(STATUSES, fill_value=0)
                .rename_axis("Status").reset_index(name="Count")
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
                apps_df["company"].value_counts().head(8)
                .rename_axis("Company").reset_index(name="Count")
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
            status_filter = st.multiselect(
                "Status", STATUSES, default=STATUSES
            )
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
            f"Showing {len(view_df)} of {total} · Edit the **Status** column"
            " directly, then click Save."
        )

        editor_src = view_df[[
            "job_id", "company", "title", "status", "ats_score",
            "applied_at", "created_at", "job_url",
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
                "company", "title", "ats_score", "applied_at",
                "created_at", "job_url",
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
            confirm_del = st.checkbox("Confirm delete", key=f"del_{app['job_id']}")
            if st.button(
                "🗑️ Delete Record", type="secondary", disabled=not confirm_del
            ):
                delete_application_supabase(app["job_id"], app["pdf_path"])
                st.toast("Application record removed.")
                st.rerun()


# ---------------------------------------------------------------------
# SECTION 4: nothing to change in Tab 2's call to save_application_supabase.
# It already passes the right arguments.
# ---------------------------------------------------------------------
