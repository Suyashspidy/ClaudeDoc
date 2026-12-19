"""Streamlit frontend for the ClaudeDoc QA Agent."""
from __future__ import annotations
import json
import os
import time

from urllib.parse import urlparse

import requests
import streamlit as st

# Configurable so the same frontend can target a local run or the remote backend.
# docker-compose passes API_BASE (the API inside the same Docker network).
API_BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000/api/v1")


def _sends_secrets_in_clear(url: str) -> bool:
    """Plain http is only allowed to this machine or to a one-word host such as Docker's `api`."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    local = host in ("localhost", "127.0.0.1", "::1") or (host != "" and "." not in host and ":" not in host)
    return parsed.scheme != "https" and not local


st.set_page_config(
    page_title="ClaudeDoc — Book Scan QA",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Login ───────────────────────────────────────────────────────────────────
def _log_out() -> None:
    for key in list(st.session_state):
        del st.session_state[key]


def _expire() -> None:
    _log_out()
    st.session_state["expired"] = True  # shown on the login screen, after the rerun
    st.rerun()


def _api(method: str, path: str, **kwargs) -> requests.Response:
    """Call the backend as the logged-in user. An expired login goes back to the login screen."""
    headers = {"Authorization": f"Bearer {st.session_state['token']}"}
    timeout = kwargs.pop("timeout", 60)
    r = requests.request(method, f"{API_BASE}{path}", headers=headers, timeout=timeout, **kwargs)
    if r.status_code == 401:
        _expire()
    return r


def _login_screen() -> None:
    st.title("📖 Book Scan QA")
    if _sends_secrets_in_clear(API_BASE) and os.environ.get("ALLOW_INSECURE_HTTP") != "true":
        st.error(f"The API address {API_BASE} is not https, so your password would travel unencrypted. "
                 "Set API_BASE to an https address (or ALLOW_INSECURE_HTTP=true on a trusted network).")
        return
    if st.session_state.pop("expired", False):
        st.warning("Your login has expired. Please log in again.")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", type="primary")
    if not submitted:
        return
    try:
        r = requests.post(f"{API_BASE}/auth/login", json={"username": username, "password": password}, timeout=30)
    except requests.RequestException:
        st.error("Could not reach the server. Please try again.")
        return
    if r.status_code == 200:
        st.session_state["token"] = r.json()["access_token"]
        st.session_state["username"] = r.json()["username"]
        st.rerun()
    elif r.status_code in (401, 422):
        st.error("Wrong username or password.")
    else:
        st.error(r.json().get("detail", "Login failed.") if r.headers.get("content-type") == "application/json"
                 else "Login failed.")


if "token" not in st.session_state:
    _login_screen()
    st.stop()


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("ClaudeDoc")
    st.caption("AI Book Scan Quality Assurance")
    st.caption(f"Logged in as **{st.session_state['username']}**")
    if st.button("Log out"):
        _log_out()
        st.rerun()
    st.divider()
    st.markdown("**What this agent detects:**")
    st.markdown("""
- 📄 Missing pages
- 📐 Skewed / rotated pages
- ⬜ Blank pages
- 🔲 Folded corners
- 🖨️ Scanner artifacts
- 🚫 Foreign objects on page
""")
    st.divider()
    st.markdown("**Your workflow:**")
    st.markdown("""
1. Upload scanned PDF
2. See which pages have issues
3. Rescan only those pages
4. Deliver clean PDF to client
""")


# ── Helper: blank pages ──────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _fetch_preview(job_id: str, page: int, token: str) -> bytes:
    # The token is an argument so it is part of the cache key: one user's previews never serve another.
    r = requests.get(f"{API_BASE}/document/{job_id}/page/{page}", timeout=30,
                     headers={"Authorization": f"Bearer {token}"})
    r.raise_for_status()
    return r.content


def _page_preview(job_id: str, page: int) -> bytes | None:
    """None when the preview fails. Failures raise inside the cache, so they are retried."""
    try:
        return _fetch_preview(job_id, page, st.session_state["token"])
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 401:
            _expire()
        return None
    except requests.RequestException:
        return None


def _render_blank_pages(report: dict, file_name: str) -> None:
    """Let the user keep the blank pages or download a copy without them."""
    blank = [p["page_number"] for p in report["pages"] if any(i["type"] == "blank" for i in p["issues"])]
    if not blank:
        return
    job_id = report["job_id"]
    st.subheader(f"Blank Pages ({len(blank)})")
    if not file_name.lower().endswith(".pdf"):
        st.info("This image appears blank.")
        return

    choice = st.radio(
        "What should happen to the blank pages?",
        ["Keep all blank pages", "Delete blank pages"],
        key=f"blank_choice_{job_id}",
        horizontal=True,
    )
    if choice == "Keep all blank pages":
        st.caption("Nothing is changed. Blank pages: " + ", ".join(map(str, blank)))
        return

    st.caption("Untick any page you want to keep. Your uploaded file is not changed; you get a new PDF.")
    per_view = 24
    first = 0
    if len(blank) > per_view:
        views = list(range(0, len(blank), per_view))
        first = st.selectbox(
            "Show", views, key=f"blank_view_{job_id}",
            format_func=lambda i: f"Blank pages {i + 1} to {min(i + per_view, len(blank))} of {len(blank)}",
        )
    keep = st.session_state.setdefault(f"blank_keep_{job_id}", set())
    for start in range(first, min(first + per_view, len(blank)), 6):
        for col, page in zip(st.columns(6), blank[start:min(start + 6, first + per_view)]):
            with col.container(border=True):
                image = _page_preview(job_id, page)
                if image:
                    st.image(image, width="stretch")
                else:
                    st.caption("Preview unavailable")
                if st.checkbox(f"Delete page {page}", value=page not in keep, key=f"blank_{job_id}_{page}"):
                    keep.discard(page)
                else:
                    keep.add(page)

    selected = [p for p in blank if p not in keep]
    if not selected:
        st.info("No pages selected, so there is nothing to delete.")
        return
    if len(selected) == report["total_pages"]:
        st.warning("Every page is blank. Keep at least one page.")
        return

    result_key = f"blank_result_{job_id}"
    if st.button(f"Delete {len(selected)} blank page(s)", type="primary"):
        with st.spinner("Creating the new PDF…"):
            try:
                r = _api("POST", f"/document/{job_id}/delete-blank-pages", json={"pages": selected}, timeout=300)
                r.raise_for_status()
                st.session_state[result_key] = (selected, r.content)
            except requests.HTTPError:
                st.error(f"Could not delete the pages: {r.text}")
            except requests.RequestException:
                st.error("Could not reach the server. Nothing was changed; please try again.")
    done, pdf = st.session_state.get(result_key, (None, None))
    if done == selected:  # hide an old result once the selection changes
        st.success(f"Deleted {len(done)} of {report['total_pages']} pages. "
                   "Page numbers in this report still refer to the original file.")
        st.download_button(
            "Download PDF without blank pages", data=pdf,
            file_name=f"{os.path.splitext(file_name)[0]}_no_blanks.pdf", mime="application/pdf",
        )


def _render_report_download(report: dict) -> None:
    st.divider()
    st.download_button(
        "Download Full Report (JSON)",
        data=json.dumps(report, indent=2),
        file_name=f"qa_report_{report['job_id'][:8]}.json",
        mime="application/json",
    )


# ── Helper: render report ────────────────────────────────────────────────────
def _render_report(report: dict, file_name: str) -> None:
    # Blank pages have their own section, so they are not listed as pages to rescan.
    pages_with_issues = [
        {**p, "issues": issues} for p in report["pages"]
        if (issues := [i for i in p["issues"] if i["type"] != "blank"])
    ]
    total = report["total_pages"]
    problem_count = len(pages_with_issues)

    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Pages", total)
    col2.metric("Pages to Rescan", problem_count,
                delta=f"{problem_count} need attention" if problem_count else None,
                delta_color="inverse")
    col3.metric("Critical Issues", report["issues_summary"]["critical"])
    col4.metric("Warnings", report["issues_summary"]["warnings"])

    _render_blank_pages(report, file_name)

    if problem_count == 0:
        st.success("No pages need rescanning.")
        _render_report_download(report)
        return

    # ── Rescan table ──
    st.subheader(f"Pages to Rescan ({problem_count})")
    st.markdown("Rescan each of these pages and replace them in your PDF before delivery.")

    SEVERITY_COLOR = {"critical": "🔴", "warning": "🟡", "info": "🔵"}
    ISSUE_LABEL = {
        "missing":          "MISSING PAGE",
        "folded":           "FOLDED CORNER",
        "scanner_artifact": "SCANNER ARTIFACT",
        "foreign_object":   "FOREIGN OBJECT",
        "skew":             "SKEWED / ROTATED",
    }

    rows = []
    for page in sorted(pages_with_issues, key=lambda p: p["page_number"]):
        for issue in page["issues"]:
            icon = SEVERITY_COLOR.get(issue["severity"], "⚪")
            label = ISSUE_LABEL.get(issue["type"], issue["type"].upper())
            rows.append({
                "Page": page["page_number"],
                "Severity": f"{icon} {issue['severity'].upper()}",
                "Issue": label,
                "Description": issue["description"],
                "Action": issue["recommended_action"],
            })

    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        column_config={
            "Page":        st.column_config.NumberColumn(width="small"),
            "Severity":    st.column_config.TextColumn(width="medium"),
            "Issue":       st.column_config.TextColumn(width="medium"),
            "Description": st.column_config.TextColumn(width="large"),
            "Action":      st.column_config.TextColumn(width="large"),
        }
    )

    # ── Quick copy list ──
    page_nums = sorted(set(p["page_number"] for p in pages_with_issues))
    st.subheader("Pages to Rescan (copy-paste list)")
    st.code(", ".join(str(p) for p in page_nums), language=None)

    # ── Scanner health ──
    health = report["scanner_health"]
    if health["cleaning_recommended"]:
        st.warning(
            f"**Scanner cleaning recommended.** Artifacts found on "
            f"{len(health['affected_pages'])} pages at consistent positions — "
            f"this is a dirty scanner lens. Clean the glass before rescanning."
        )

    _render_report_download(report)


# ── Main upload page ─────────────────────────────────────────────────────────
st.title("📖 Book Scan QA")
st.markdown("Upload a scanned PDF to find pages that need to be rescanned before sending to your client.")

uploaded_file = st.file_uploader(
    "Drop your scanned PDF here",
    type=["pdf", "png", "jpg", "jpeg", "tiff", "tif", "bmp"],
    help="Max 200 MB.",
)

if uploaded_file is not None:
    st.info(f"**{uploaded_file.name}** — {uploaded_file.size / 1024 / 1024:.1f} MB")

    if st.button("Run QA Check", type="primary", use_container_width=True):

        with st.spinner("Uploading…"):
            resp = _api(
                "POST", "/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                timeout=120,
            )
        if resp.status_code != 200:
            try:
                reason = resp.json()["detail"]
            except (ValueError, KeyError, TypeError):
                reason = resp.text
            st.error(f"Upload failed: {reason}")
            st.stop()

        job_id = resp.json()["job_id"]

        progress_bar = st.progress(0, text="Starting…")
        while True:
            sr = _api("GET", f"/status/{job_id}", timeout=10)
            if sr.status_code != 200:
                st.error("Lost connection to server.")
                st.stop()
            s = sr.json()
            pct = int(s.get("progress", 0))
            msg = s.get("message", "Processing…")
            progress_bar.progress(min(pct, 100), text=msg)

            if s["status"] == "completed":
                break
            if s["status"] == "failed":
                st.error(f"Processing failed: {s.get('error', 'Unknown error')}")
                st.stop()
            time.sleep(2)

        progress_bar.progress(100, text="Done!")

        rr = _api("GET", f"/report/{job_id}", timeout=30)
        if rr.status_code != 200:
            st.error("Could not load report.")
            st.stop()

        # Kept in the session: every click reruns this script, and the report must survive it.
        st.session_state["result"] = (uploaded_file.file_id, uploaded_file.name, rr.json())

    file_id, file_name, report = st.session_state.get("result", (None, None, None))
    if file_id == uploaded_file.file_id:
        _render_report(report, file_name)
