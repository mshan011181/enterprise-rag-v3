import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

API_URL = "http://127.0.0.1:8000"

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(page_title="Enterprise RAG", layout="wide", page_icon="🏢")

st.markdown("""
<style>
/* ── Base ── */
.main { background-color: #f0f2f6; }
h1 { color: #1f4e79; }

/* ── Home nav cards ── */
.nav-card {
    background: white;
    border-radius: 14px;
    padding: 28px 20px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    border-top: 5px solid #1f77b4;
    transition: transform 0.15s;
    min-height: 130px;
    cursor: pointer;
}
.nav-card:hover { transform: translateY(-3px); box-shadow: 0 6px 20px rgba(0,0,0,0.13); }
.nav-card .icon  { font-size: 2.2rem; }
.nav-card .label { font-size: 1rem; font-weight: 600; color: #1f4e79; margin-top: 8px; }
.nav-card .sub   { font-size: 0.78rem; color: #666; margin-top: 4px; }

/* ── Section banners ── */
.section-doc   { background:#e8f4fd; border-left:5px solid #1f77b4; padding:12px 16px; border-radius:6px; margin-bottom:12px; }
.section-web   { background:#e8f8f0; border-left:5px solid #2e7d32; padding:12px 16px; border-radius:6px; margin-bottom:12px; }
.section-yt    { background:#fff4e5; border-left:5px solid #e65100; padding:12px 16px; border-radius:6px; margin-bottom:12px; }
.section-agent { background:#f3e5f5; border-left:5px solid #7b1fa2; padding:12px 16px; border-radius:6px; margin-bottom:12px; }
.section-sql   { background:#e3f2fd; border-left:5px solid #0277bd; padding:12px 16px; border-radius:6px; margin-bottom:12px; }
.section-admin { background:#fce4ec; border-left:5px solid #c62828; padding:12px 16px; border-radius:6px; margin-bottom:12px; }
.section-img   { background:#f3e5f5; border-left:5px solid #6a1b9a; padding:12px 16px; border-radius:6px; margin-bottom:12px; }
.section-pw    { background:#e8f5e9; border-left:5px solid #2e7d32; padding:12px 16px; border-radius:6px; margin-bottom:12px; }
.section-mon   { background:#fff8e1; border-left:5px solid #f9a825; padding:12px 16px; border-radius:6px; margin-bottom:12px; }

/* ── Chat bubbles ── */
.bubble-user { display:flex; justify-content:flex-end; margin:6px 0; }
.bubble-user div { background:#1f77b4; color:white; padding:10px 14px; border-radius:18px 18px 4px 18px; max-width:70%; font-size:0.9rem; }
.bubble-bot  { display:flex; justify-content:flex-start; margin:6px 0; }
.bubble-bot  div { background:#f0f2f6; color:#1a1a1a; padding:10px 14px; border-radius:18px 18px 18px 4px; max-width:70%; font-size:0.9rem; border:1px solid #dde1e7; }

/* ── Buttons ── */
.stButton>button { background-color:#1f77b4; color:white; border-radius:8px; border:none; font-weight:500; }
.stButton>button:hover { background-color:#155a8a; }
.stDownloadButton>button { background-color:#2e7d32; color:white; border-radius:8px; }

/* ── Back button ── */
div[data-testid="stButton"] button[kind="secondary"] { background:#e0e0e0 !important; color:#333 !important; }
</style>
""", unsafe_allow_html=True)

# =====================================================
# SESSION DEFAULTS
# =====================================================

for key in ["token", "username", "role", "page"]:
    if key not in st.session_state:
        st.session_state[key] = None
if st.session_state["page"] is None:
    st.session_state["page"] = "home"

# =====================================================
# HELPERS
# =====================================================

def auth_headers():
    return {"Authorization": f"Bearer {st.session_state['token']}"}

def go(page):
    st.session_state["page"] = page
    st.rerun()

def do_logout():
    for key in list(st.session_state.keys()):
        del st.session_state[key]

def page_header(icon, title, subtitle, banner_class):
    col_back, col_title = st.columns([1, 9])
    with col_back:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("← Back", key="btn_back_top"):
            go("home")
    with col_title:
        st.markdown(
            f'<div class="{banner_class}">{icon} <strong style="font-size:1.2rem">{title}</strong>'
            f'<br><small>{subtitle}</small></div>',
            unsafe_allow_html=True
        )

def render_history_collapsible(history, label="Conversation History"):
    """Render chat history inside a collapsible expander."""
    with st.expander(f"💬 {label} ({len(history)//2} turn(s))", expanded=False):
        if not history:
            st.info("No conversation history yet.")
            return
        for msg in history:
            content = msg.get("content", "").replace("<", "&lt;").replace(">", "&gt;")
            if msg.get("role") == "user":
                st.markdown(
                    f'<div class="bubble-user"><div><b>🧑 You</b><br>{content}</div></div>',
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div class="bubble-bot"><div><b>🤖 Assistant</b><br>{content}</div></div>',
                    unsafe_allow_html=True)

def render_deletable_list(items, id_field, columns_def, session_key, confirm_key,
                          delete_fn, refresh_fn, empty_msg="No items yet."):
    if not items:
        st.info(empty_msg)
        return
    st.markdown(f"**{len(items)} item(s) saved**")
    if session_key not in st.session_state:
        st.session_state[session_key] = {}
    col_widths = [0.4] + [c[2] for c in columns_def]
    hdr_cols = st.columns(col_widths)
    hdr_cols[0].markdown("**✓**")
    for i, (label, _, _) in enumerate(columns_def):
        hdr_cols[i + 1].markdown(f"**{label}**")
    st.markdown("---")
    for item in items:
        iid = item[id_field]
        row_cols = st.columns(col_widths)
        with row_cols[0]:
            checked = st.checkbox("", key=f"{session_key}_chk_{iid}",
                                  value=st.session_state[session_key].get(iid, False))
            st.session_state[session_key][iid] = checked
        for i, (_, key, _) in enumerate(columns_def):
            row_cols[i + 1].markdown(str(item.get(key, "")))
    selected = [item for item in items if st.session_state[session_key].get(item[id_field], False)]
    st.markdown("---")
    if not selected:
        st.caption("☝️ Check one or more items above to delete them.")
        return
    names = ", ".join([str(item.get(columns_def[0][1], "")) for item in selected])
    st.warning(f"⚠️ Selected for deletion: **{names}**")
    if confirm_key not in st.session_state:
        st.session_state[confirm_key] = False
    if not st.session_state[confirm_key]:
        if st.button(f"🗑️ Delete {len(selected)} Selected", key=f"{confirm_key}_req"):
            st.session_state[confirm_key] = True
            st.rerun()
    else:
        st.error(f"🚨 Permanently remove **{len(selected)} item(s)**? Cannot be undone.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("✅ Yes, Delete", key=f"{confirm_key}_yes"):
                prog = st.progress(0); status = st.empty(); errors = []
                for i, item in enumerate(selected):
                    status.text(f"🧹 Deleting {item.get(columns_def[0][1], '')}...")
                    prog.progress(int((i / len(selected)) * 90))
                    resp = delete_fn(item)
                    if resp.status_code != 200 or "error" in resp.json():
                        errors.append(str(item.get(columns_def[0][1], "")))
                prog.progress(100)
                if errors:
                    st.error(f"Failed: {', '.join(errors)}")
                else:
                    status.text("✅ Deleted!")
                    st.success(f"✅ {len(selected)} item(s) deleted.")
                st.session_state[session_key] = {}
                st.session_state[confirm_key] = False
                st.rerun()
        with c2:
            if st.button("❌ Cancel", key=f"{confirm_key}_cancel"):
                st.session_state[confirm_key] = False
                st.rerun()

# =====================================================
# LOGIN / REGISTER
# =====================================================

def show_auth_screen():
    st.markdown("""
    <div style="max-width:480px;margin:60px auto;text-align:center;">
        <div style="font-size:3rem;">🏢</div>
        <h1 style="color:#1f4e79;margin:8px 0 4px;">Enterprise RAG</h1>
        <p style="color:#666;margin-bottom:24px;">AI-powered knowledge platform</p>
    </div>
    """, unsafe_allow_html=True)

    col_l, col_m, col_r = st.columns([1, 2, 1])
    with col_m:
        tab_login, tab_register = st.tabs(["🔑 Login", "📝 Register"])
        with tab_login:
            login_user = st.text_input("Username", key="login_user")
            login_pass = st.text_input("Password", type="password", key="login_pass")
            if st.button("🔑 Login", key="btn_login", use_container_width=True):
                if not login_user or not login_pass:
                    st.warning("Enter both username and password.")
                else:
                    with st.spinner("Authenticating..."):
                        try:
                            resp = requests.post(f"{API_URL}/auth/login",
                                                 json={"username": login_user, "password": login_pass})
                            if resp.status_code == 200:
                                data = resp.json()
                                st.session_state["token"]    = data["access_token"]
                                st.session_state["username"] = data["username"]
                                st.session_state["role"]     = data["role"]
                                st.session_state["page"]     = "home"
                                st.success(f"✅ Welcome, **{data['username']}**!")
                                st.rerun()
                            else:
                                st.error(f"❌ {resp.json().get('detail', 'Login failed.')}")
                        except Exception as e:
                            st.error(f"❌ Cannot connect to API: {e}")
        with tab_register:
            reg_user  = st.text_input("Username (min 3 chars)", key="reg_user")
            reg_email = st.text_input("Email", key="reg_email")
            reg_pass  = st.text_input("Password (min 6 chars)", type="password", key="reg_pass")
            reg_pass2 = st.text_input("Confirm Password", type="password", key="reg_pass2")
            if st.button("📝 Create Account", key="btn_register", use_container_width=True):
                if not reg_user or not reg_email or not reg_pass:
                    st.warning("All fields are required.")
                elif reg_pass != reg_pass2:
                    st.error("❌ Passwords do not match.")
                elif len(reg_pass) < 6:
                    st.error("❌ Password too short.")
                elif len(reg_user) < 3:
                    st.error("❌ Username too short.")
                else:
                    with st.spinner("Creating account..."):
                        resp = requests.post(f"{API_URL}/auth/register",
                                             json={"username": reg_user, "email": reg_email, "password": reg_pass})
                    if resp.status_code == 200:
                        st.success("✅ Account created! You can now log in.")
                    else:
                        st.error(f"❌ {resp.json().get('detail', 'Registration failed.')}")

# =====================================================
# HOME PAGE
# =====================================================

def show_home():
    user_id = st.session_state["username"]
    role    = st.session_state["role"]

    # Top bar
    col_l, col_r = st.columns([6, 1])
    with col_l:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:14px;margin-bottom:4px;">
            <span style="font-size:2.4rem;">🏢</span>
            <div>
                <h1 style="margin:0;color:#1f4e79;font-size:2rem;">Enterprise RAG</h1>
                <span style="color:#666;font-size:0.9rem;">AI-powered knowledge platform</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        badge = "🛡️ Admin" if role == "admin" else "👤 User"
        st.caption(f"{badge} — logged in as **{user_id}**")
    with col_r:
        st.markdown("<br><br>", unsafe_allow_html=True)
        if st.button("🚪 Logout", key="btn_logout"):
            do_logout()
            st.rerun()

    st.divider()
    st.markdown("### 🚀 Select a module to get started")

    # Row 1: 4 cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="nav-card"><div class="icon">📄</div><div class="label">Document RAG</div><div class="sub">Upload & query PDF, Excel, CSV, TXT</div></div>', unsafe_allow_html=True)
        if st.button("Open →", key="nav_doc", use_container_width=True):
            go("doc_rag")
    with c2:
        st.markdown('<div class="nav-card" style="border-color:#2e7d32"><div class="icon">🌐</div><div class="label">Web RAG</div><div class="sub">Index and query web pages</div></div>', unsafe_allow_html=True)
        if st.button("Open →", key="nav_web", use_container_width=True):
            go("web_rag")
    with c3:
        st.markdown('<div class="nav-card" style="border-color:#e65100"><div class="icon">▶️</div><div class="label">YouTube RAG</div><div class="sub">Index & query video transcripts</div></div>', unsafe_allow_html=True)
        if st.button("Open →", key="nav_yt", use_container_width=True):
            go("yt_rag")
    with c4:
        st.markdown('<div class="nav-card" style="border-color:#6a1b9a"><div class="icon">🖼️</div><div class="label">Image RAG</div><div class="sub">Analyse images & extract tables to Excel</div></div>', unsafe_allow_html=True)
        if st.button("Open →", key="nav_img", use_container_width=True):
            go("img_rag")

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2: 4 cards
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.markdown('<div class="nav-card" style="border-color:#0277bd"><div class="icon">🗄️</div><div class="label">Structured Data (SQL)</div><div class="sub">Query database in plain English or SQL</div></div>', unsafe_allow_html=True)
        if st.button("Open →", key="nav_sql", use_container_width=True):
            go("sql")
    with c6:
        st.markdown('<div class="nav-card" style="border-color:#7b1fa2"><div class="icon">🤖</div><div class="label">Agent Smart Router</div><div class="sub">Auto-routes to SQL, RAG, or both</div></div>', unsafe_allow_html=True)
        if st.button("Open →", key="nav_agent", use_container_width=True):
            go("agent")
    with c7:
        st.markdown('<div class="nav-card" style="border-color:#f9a825"><div class="icon">🖥️</div><div class="label">System Monitoring</div><div class="sub">CPU, RAM, service health dashboard</div></div>', unsafe_allow_html=True)
        if st.button("Open →", key="nav_mon", use_container_width=True):
            go("monitoring")
    with c8:
        st.markdown('<div class="nav-card" style="border-color:#2e7d32"><div class="icon">🔑</div><div class="label">Password Reset</div><div class="sub">Change your account password</div></div>', unsafe_allow_html=True)
        if st.button("Open →", key="nav_pw", use_container_width=True):
            go("password")

    # Admin card (row 3, only visible to admins)
    if role == "admin":
        st.markdown("<br>", unsafe_allow_html=True)
        c9, _, _, _ = st.columns(4)
        with c9:
            st.markdown('<div class="nav-card" style="border-color:#c62828"><div class="icon">🛡️</div><div class="label">Admin Panel</div><div class="sub">User management & password resets</div></div>', unsafe_allow_html=True)
            if st.button("Open →", key="nav_admin", use_container_width=True):
                go("admin")

# =====================================================
# PAGE: DOCUMENT RAG
# =====================================================

def show_doc_rag():
    user_id = st.session_state["username"]
    token   = st.session_state["token"]
    page_header("📄", "Document RAG", "Upload and query PDF, Excel, CSV, or TXT files", "section-doc")

    # ── Upload section ──
    category = st.text_input("Category (e.g. finance, hr, legal)", key="doc_category")
    uploaded_file = st.file_uploader("Upload Document", type=["pdf", "xlsx", "xls", "csv", "txt"],
                                      help="Supported: PDF, Excel, CSV, TXT")
    if st.button("⬆️ Upload & Index Document", key="btn_upload"):
        if not uploaded_file:
            st.warning("⚠️ Please select a file first.")
        elif not category:
            st.warning("⚠️ Please enter a category.")
        else:
            prog = st.progress(0); status = st.empty()
            status.text("📤 Uploading..."); prog.progress(30)
            resp = requests.post(
                f"{API_URL}/upload",
                files={"file": uploaded_file},
                data={"user_id": user_id, "category": category, "token": token}
            )
            prog.progress(100)
            if resp.status_code == 200:
                d = resp.json()
                if "error" in d:
                    status.text("❌ Failed."); st.error(d["error"])
                else:
                    status.text("✅ Done!")
                    st.success(f"✅ **{uploaded_file.name}** indexed under **{category}**")
                    st.session_state.pop("file_registry", None)
            else:
                status.text("❌ Failed.")
                st.error(resp.json().get("detail", "Upload failed."))

    st.divider()

    # ── Load file list for smart picker ──
    if "file_registry" not in st.session_state:
        fl = requests.get(f"{API_URL}/files/{user_id}", headers=auth_headers())
        st.session_state["file_registry"] = fl.json().get("files", []) if fl.status_code == 200 else []

    file_list = st.session_state.get("file_registry", [])
    file_names = [f["filename"] for f in file_list]

    # ── Smart file targeting ──
    # "Auto (smart routing)" = the API will automatically pick the best matching doc
    # User can also pin a specific file to force searching only that one
    st.markdown("**🎯 Document targeting**")
    file_options = ["🤖 Auto (smart routing)"] + file_names
    selected_file_option = st.selectbox(
        "Which document to search?",
        options=file_options,
        index=0,
        key="doc_file_selector",
        help=(
            "Auto: the system embeds your question and picks the most relevant document automatically.\n"
            "Pin a specific file to force-search only that document."
        )
    )

    if selected_file_option == "🤖 Auto (smart routing)":
        target_filename = None
        target_category = None
        if len(file_names) > 1:
            st.caption("🤖 Auto mode: your question will be matched against all documents and the best one will be selected.")
        elif len(file_names) == 1:
            st.caption(f"📄 Only one document indexed: **{file_names[0]}**")
    else:
        target_filename = selected_file_option
        # Look up category for the pinned file
        target_category = next(
            (f.get("category") for f in file_list if f["filename"] == selected_file_option),
            None
        )
        st.caption(f"📌 Pinned to: **{selected_file_option}**" +
                   (f" (category: {target_category})" if target_category else ""))

    # ── Ask RAG ──
    st.divider()
    rag_q = st.text_input("Ask a question about your documents", key="doc_rag_q")
    if st.button("🔍 Ask Document RAG", key="btn_doc_ask") and rag_q:
        prog = st.progress(0); status = st.empty()
        status.text("🔍 Searching..."); prog.progress(40)

        payload = {
            "user_id":    user_id,
            "message":    rag_q,
            "source_type": "file",
        }
        if target_filename:
            payload["filename"] = target_filename
        elif target_category:
            payload["category"] = target_category

        resp = requests.post(
            f"{API_URL}/chat/source",
            json=payload,
            headers=auth_headers()
        )
        prog.progress(100); status.text("✅ Done")
        if resp.status_code == 200:
            data   = resp.json()
            answer = data.get("response", "No response.")
            st.markdown(f"**Question:** {rag_q}")
            st.markdown("**Answer:**")
            st.write(answer)
            doc_hist = st.session_state.get("doc_history", [])
            doc_hist.append({"role": "user",      "content": rag_q})
            doc_hist.append({"role": "assistant", "content": answer})
            st.session_state["doc_history"] = doc_hist
        else:
            st.error(f"❌ {resp.text[:300]}")

    # ── History controls ──
    col_h, col_c, _ = st.columns([1, 1, 4])
    with col_h:
        if st.button("📜 Load History", key="btn_doc_hist"):
            r = requests.get(f"{API_URL}/memory/source/{user_id}/file", headers=auth_headers())
            if r.status_code == 200:
                st.session_state["doc_history"] = r.json().get("history", [])
            else:
                st.error(f"Failed to load history: {r.text[:200]}")
    with col_c:
        if st.button("🧹 Clear Memory", key="btn_doc_clr"):
            r = requests.delete(f"{API_URL}/memory/source/{user_id}/file", headers=auth_headers())
            if r.status_code == 200:
                st.success("✅ Cleared.")
            else:
                st.error("❌ Failed to clear memory.")
            st.session_state.pop("doc_history", None)

    if "doc_history" in st.session_state and st.session_state["doc_history"]:
        render_history_collapsible(st.session_state["doc_history"], "Document RAG History")

    st.divider()

    # ── File list with Re-index capability ──
    st.subheader("📁 Uploaded Files")

    col_ref, col_reindex_all, col_debug = st.columns([1, 1.5, 1.5])
    with col_ref:
        if st.button("🔄 Refresh", key="btn_doc_refresh"):
            fl = requests.get(f"{API_URL}/files/{user_id}", headers=auth_headers())
            st.session_state["file_registry"] = fl.json().get("files", []) if fl.status_code == 200 else []

    with col_reindex_all:
        if st.button("🔁 Re-index All Files", key="btn_reindex_all", help="Re-read all files from disk and re-insert into ChromaDB. Use this if RAG returns 'not indexed' for files that are already uploaded."):
            with st.spinner("Re-indexing all files... this may take a minute."):
                resp = requests.post(
                    f"{API_URL}/files/reindex",
                    json={"user_id": user_id, "file_id": "ALL"},
                    headers=auth_headers(),
                    timeout=300
                )
            if resp.status_code == 200:
                data = resp.json()
                st.success(f"✅ {data.get('summary', 'Done')}")
                details = data.get("details", [])
                for d in details:
                    icon = "✅" if d["status"] == "reindexed" else ("⚠️" if d["status"] == "skipped" else "❌")
                    reason = f" — {d.get('reason', '')}" if d.get("reason") else ""
                    st.caption(f"{icon} **{d['filename']}**: {d['status']}{reason}")
                if any(d["status"] == "skipped" for d in details):
                    st.info("ℹ️ Skipped files are not on disk. Please **re-upload** them — they were indexed before file-saving was enabled.")
            else:
                st.error(f"❌ Re-index failed: {resp.text[:200]}")

    with col_debug:
        if st.button("🔍 Debug ChromaDB", key="btn_debug_chroma", help="See what metadata is actually stored in ChromaDB. Use this to diagnose filename filter issues."):
            resp = requests.get(f"{API_URL}/debug/collection/{user_id}", headers=auth_headers())
            if resp.status_code == 200:
                data = resp.json()
                st.caption(f"**Total items in ChromaDB:** {data.get('total_items', '?')}")
                sample = data.get("sample_by_source", {})
                for src_type, items in sample.items():
                    st.caption(f"**Source: {src_type}** ({len(items)} shown)")
                    for item in items:
                        fn  = item.get("filename", "NOT_FOUND")
                        cat = item.get("category", "?")
                        st.caption(f"  • filename=`{fn}` | category=`{cat}` | keys: {item.get('metadata_keys', [])}")
                if data.get("note"):
                    st.warning(data["note"])
            else:
                st.error(f"❌ Debug failed: {resp.text[:200]}")

    # ── Per-file re-index button in the list ──
    file_reg = st.session_state.get("file_registry", [])
    if file_reg:
        hdr_cols = st.columns([0.4, 3, 1.5, 2, 1.2])
        hdr_cols[0].markdown("**✓**")
        hdr_cols[1].markdown("**Filename**")
        hdr_cols[2].markdown("**Category**")
        hdr_cols[3].markdown("**Uploaded At**")
        hdr_cols[4].markdown("**Action**")
        st.markdown("---")

        reindex_targets = []
        checks_key = "file_checks_v2"
        for i, item in enumerate(file_reg):
            row_cols = st.columns([0.4, 3, 1.5, 2, 1.2])
            checked = row_cols[0].checkbox("", key=f"fc_{item['file_id']}", label_visibility="collapsed")
            if checked:
                reindex_targets.append(item)
            row_cols[1].write(item.get("filename", ""))
            row_cols[2].write(item.get("category", ""))
            row_cols[3].write(item.get("uploaded_at", ""))
            if row_cols[4].button("🔁 Re-index", key=f"reindex_{item['file_id']}",
                                   help=f"Re-index {item['filename']} from disk"):
                with st.spinner(f"Re-indexing {item['filename']}..."):
                    resp = requests.post(
                        f"{API_URL}/files/reindex",
                        json={"user_id": user_id, "file_id": item["file_id"]},
                        headers=auth_headers(),
                        timeout=120
                    )
                if resp.status_code == 200:
                    d = resp.json()
                    detail = d.get("details", [{}])[0]
                    if detail.get("status") == "reindexed":
                        st.success(f"✅ **{item['filename']}** re-indexed successfully!")
                    elif detail.get("status") == "skipped":
                        st.warning(f"⚠️ {detail.get('reason', 'File not on disk.')} Please re-upload the file.")
                    else:
                        st.error(f"❌ {detail.get('reason', 'Unknown error')}")
                else:
                    st.error(f"❌ Failed: {resp.text[:200]}")

        if reindex_targets:
            if st.button(f"🗑️ Delete {len(reindex_targets)} Selected", key="btn_bulk_delete_files"):
                for item in reindex_targets:
                    requests.delete(f"{API_URL}/files/delete",
                                    json={"user_id": user_id, "file_id": item["file_id"]},
                                    headers=auth_headers())
                fl = requests.get(f"{API_URL}/files/{user_id}", headers=auth_headers())
                st.session_state["file_registry"] = fl.json().get("files", []) if fl.status_code == 200 else []
                st.success(f"✅ Deleted {len(reindex_targets)} file(s).")
                st.rerun()
    else:
        st.caption("No documents uploaded yet.")

# =====================================================
# PAGE: WEB RAG
# =====================================================

def show_web_rag():
    user_id = st.session_state["username"]
    page_header("🌐", "Web RAG", "Index webpage URLs and query their content exclusively", "section-web")

    # Add web link
    with st.expander("➕ Add a New Web Page", expanded=True):
        web_url = st.text_input("Webpage URL", placeholder="https://example.com/article", key="web_url")
        web_cat = st.text_input("Category", key="web_cat")
        if st.button("🌐 Index Web Page", key="btn_web_add"):
            if not web_url:
                st.warning("⚠️ Enter a URL.")
            elif not web_cat:
                st.warning("⚠️ Enter a category.")
            else:
                with st.spinner(f"Fetching {web_url} ..."):
                    resp = requests.post(f"{API_URL}/weblinks/add",
                                         json={"user_id": user_id, "url": web_url, "category": web_cat},
                                         headers=auth_headers())
                data = resp.json()
                if "error" in data:
                    st.error(f"❌ {data['error']}")
                else:
                    st.success(f"✅ **{data.get('title', web_url)}** indexed!")
                    st.session_state.pop("web_registry", None)

    st.divider()
    # ── Ask RAG ──
    if "web_registry" not in st.session_state:
        wr = requests.get(f"{API_URL}/weblinks/{user_id}", headers=auth_headers())
        st.session_state["web_registry"] = wr.json().get("weblinks", []) if wr.status_code == 200 else []

    web_saved = st.session_state.get("web_registry", [])
    web_cats  = ["All web pages"] + sorted(set(w["category"] for w in web_saved))
    web_filter = st.selectbox("Filter by category (optional)", web_cats, key="web_filter_cat")
    web_q = st.text_input("Ask a question about your saved web pages", key="web_rag_q")

    col1, col2, col3, _ = st.columns([1, 1, 1, 3])
    with col1:
        ask_web = st.button("🌐 Ask Web RAG", key="btn_web_ask")
    with col2:
        load_hist = st.button("📜 Load History", key="btn_web_hist")
    with col3:
        if st.button("🧹 Clear Memory", key="btn_web_clr"):
            # FIX: use /memory/source/{user_id}/weblink
            r = requests.delete(f"{API_URL}/memory/source/{user_id}/weblink", headers=auth_headers())
            if r.status_code == 200:
                st.success("✅ Cleared.")
            else:
                st.error("❌ Failed to clear memory.")
            st.session_state.pop("web_history", None)

    if ask_web and web_q:
        prog = st.progress(0); status = st.empty()
        status.text("🔍 Searching web pages..."); prog.progress(40)
        selected_cat = None if web_filter == "All web pages" else web_filter
        resp = requests.post(
            f"{API_URL}/chat/source",
            json={"user_id": user_id, "message": web_q, "source_type": "weblink", "category": selected_cat},
            headers=auth_headers()
        )
        prog.progress(100); status.text("✅ Done")
        if resp.status_code == 200:
            data   = resp.json()
            answer = data.get("response", "")
            st.markdown(f"**Question:** {web_q}")
            st.markdown("**Answer:**")
            st.write(answer)
            # Append to in-session history
            web_hist = st.session_state.get("web_history", [])
            web_hist.append({"role": "user",      "content": web_q})
            web_hist.append({"role": "assistant", "content": answer})
            st.session_state["web_history"] = web_hist
        else:
            st.error(f"❌ {resp.text[:300]}")

    # FIX: Load History uses /memory/source/{user_id}/weblink
    if load_hist:
        r = requests.get(f"{API_URL}/memory/source/{user_id}/weblink", headers=auth_headers())
        if r.status_code == 200:
            st.session_state["web_history"] = r.json().get("history", [])
        else:
            st.error(f"Failed to load history: {r.text[:200]}")

    if "web_history" in st.session_state and st.session_state["web_history"]:
        render_history_collapsible(st.session_state["web_history"], "Web RAG History")

    st.divider()
    st.subheader("📋 Saved Web Links")
    if st.button("🔄 Refresh", key="btn_web_refresh"):
        wr = requests.get(f"{API_URL}/weblinks/{user_id}", headers=auth_headers())
        st.session_state["web_registry"] = wr.json().get("weblinks", []) if wr.status_code == 200 else []

    render_deletable_list(
        items       = st.session_state.get("web_registry", []),
        id_field    = "link_id",
        columns_def = [("Title", "title", 2.5), ("URL", "url", 3), ("Category", "category", 1.5), ("Added At", "added_at", 2)],
        session_key = "web_checks",
        confirm_key = "web_confirm_delete",
        delete_fn   = lambda item: requests.delete(f"{API_URL}/weblinks/delete",
                          json={"user_id": user_id, "link_id": item["link_id"]}, headers=auth_headers()),
        refresh_fn  = lambda: requests.get(f"{API_URL}/weblinks/{user_id}", headers=auth_headers()).json().get("weblinks", []),
        empty_msg   = "No web links saved yet."
    )

# =====================================================
# PAGE: YOUTUBE RAG
# =====================================================

def show_yt_rag():
    user_id = st.session_state["username"]
    page_header("▶️", "YouTube RAG", "Index video transcripts and query them exclusively", "section-yt")

    with st.expander("➕ Add a New YouTube Video", expanded=True):
        yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", key="yt_url")
        yt_cat = st.text_input("Category", key="yt_cat")
        if st.button("▶️ Index YouTube Video", key="btn_yt_add"):
            if not yt_url:
                st.warning("⚠️ Enter a YouTube URL.")
            elif not yt_cat:
                st.warning("⚠️ Enter a category.")
            else:
                with st.spinner("Fetching transcript and indexing..."):
                    resp = requests.post(f"{API_URL}/youtubelinks/add",
                                         json={"user_id": user_id, "url": yt_url, "category": yt_cat},
                                         headers=auth_headers())
                data = resp.json()
                if "error" in data:
                    st.error(f"❌ {data['error']}")
                else:
                    st.success(f"✅ **{data.get('title', yt_url)}** indexed!")
                    st.session_state.pop("yt_registry", None)

    st.divider()
    if "yt_registry" not in st.session_state:
        yr = requests.get(f"{API_URL}/youtubelinks/{user_id}", headers=auth_headers())
        st.session_state["yt_registry"] = yr.json().get("youtubelinks", []) if yr.status_code == 200 else []

    yt_saved  = st.session_state.get("yt_registry", [])
    yt_cats   = ["All YouTube videos"] + sorted(set(y["category"] for y in yt_saved))
    yt_filter = st.selectbox("Filter by category (optional)", yt_cats, key="yt_filter_cat")
    yt_q      = st.text_input("Ask a question about your saved YouTube videos", key="yt_rag_q")

    col1, col2, col3, _ = st.columns([1, 1, 1, 3])
    with col1:
        ask_yt    = st.button("▶️ Ask YouTube RAG", key="btn_yt_ask")
    with col2:
        load_hist = st.button("📜 Load History", key="btn_yt_hist")
    with col3:
        if st.button("🧹 Clear Memory", key="btn_yt_clr"):
            # FIX: use /memory/source/{user_id}/youtube
            r = requests.delete(f"{API_URL}/memory/source/{user_id}/youtube", headers=auth_headers())
            if r.status_code == 200:
                st.success("✅ Cleared.")
            else:
                st.error("❌ Failed to clear memory.")
            st.session_state.pop("yt_history", None)

    if ask_yt and yt_q:
        prog = st.progress(0); status = st.empty()
        status.text("🔍 Searching transcripts..."); prog.progress(40)
        selected_cat = None if yt_filter == "All YouTube videos" else yt_filter
        resp = requests.post(
            f"{API_URL}/chat/source",
            json={"user_id": user_id, "message": yt_q, "source_type": "youtube", "category": selected_cat},
            headers=auth_headers()
        )
        prog.progress(100); status.text("✅ Done")
        if resp.status_code == 200:
            data   = resp.json()
            answer = data.get("response", "")
            st.markdown(f"**Question:** {yt_q}")
            st.markdown("**Answer:**")
            st.write(answer)
            # Append to in-session history
            yt_hist = st.session_state.get("yt_history", [])
            yt_hist.append({"role": "user",      "content": yt_q})
            yt_hist.append({"role": "assistant", "content": answer})
            st.session_state["yt_history"] = yt_hist
        else:
            st.error(f"❌ {resp.text[:300]}")

    # FIX: Load History uses /memory/source/{user_id}/youtube
    if load_hist:
        r = requests.get(f"{API_URL}/memory/source/{user_id}/youtube", headers=auth_headers())
        if r.status_code == 200:
            st.session_state["yt_history"] = r.json().get("history", [])
        else:
            st.error(f"Failed to load history: {r.text[:200]}")

    if "yt_history" in st.session_state and st.session_state["yt_history"]:
        render_history_collapsible(st.session_state["yt_history"], "YouTube RAG History")

    st.divider()
    st.subheader("📋 Saved YouTube Videos")
    if st.button("🔄 Refresh", key="btn_yt_refresh"):
        yr = requests.get(f"{API_URL}/youtubelinks/{user_id}", headers=auth_headers())
        st.session_state["yt_registry"] = yr.json().get("youtubelinks", []) if yr.status_code == 200 else []

    render_deletable_list(
        items       = st.session_state.get("yt_registry", []),
        id_field    = "link_id",
        columns_def = [("Title", "title", 2.5), ("URL", "url", 3), ("Category", "category", 1.5), ("Added At", "added_at", 2)],
        session_key = "yt_checks",
        confirm_key = "yt_confirm_delete",
        delete_fn   = lambda item: requests.delete(f"{API_URL}/youtubelinks/delete",
                          json={"user_id": user_id, "link_id": item["link_id"]}, headers=auth_headers()),
        refresh_fn  = lambda: requests.get(f"{API_URL}/youtubelinks/{user_id}", headers=auth_headers()).json().get("youtubelinks", []),
        empty_msg   = "No YouTube videos saved yet."
    )

# =====================================================
# PAGE: IMAGE RAG
# =====================================================

def show_img_rag():
    user_id = st.session_state["username"]
    token   = st.session_state["token"]
    page_header("🖼️", "Image RAG", "Upload images — extract all tables into one Excel file (no LLM needed)", "section-img")

    st.info(
        "💡 Upload one or more images (bills, invoices, receipts, table screenshots). "
        "The system uses **OpenCV grid-line detection + OCR** to find and extract every table, "
        "then combines all results into a single downloadable Excel file — "
        "**no Ollama vision model required**."
    )

    with st.expander("⚙️ Setup requirements", expanded=False):
        st.markdown("""
**Required (already installed with this app):**
- `opencv-python-headless`, `pytesseract`, `Pillow`, `numpy`
- **Tesseract OCR engine** (system package):
  - Linux: `sudo apt install tesseract-ocr`
  - macOS: `brew install tesseract`
  - Windows: Download from [github.com/tesseract-ocr](https://github.com/tesseract-ocr/tesseract/releases)

**Optional (enhanced AI descriptions):**
- `ollama pull llava` — adds natural language image summaries (auto-detected)
""")

    uploaded_imgs = st.file_uploader(
        "Upload Images",
        type=["png", "jpg", "jpeg", "webp", "gif"],
        accept_multiple_files=True,
        key="img_uploader"
    )

    if uploaded_imgs:
        st.markdown(f"**{len(uploaded_imgs)} image(s) selected:**")
        cols = st.columns(min(len(uploaded_imgs), 4))
        for i, img in enumerate(uploaded_imgs):
            with cols[i % 4]:
                st.image(img, caption=img.name, use_container_width=True)

    if st.button("🔍 Analyse Images & Generate Excel", key="btn_img_analyse"):
        if not uploaded_imgs:
            st.warning("⚠️ Please upload at least one image.")
        else:
            n = len(uploaded_imgs)
            prog   = st.progress(0)
            status = st.empty()

            # Show realistic per-image progress steps
            status.text(f"🔍 Running OCR on {n} image(s)... (may take 30–120s per image on Windows)")
            prog.progress(10)

            files_payload = [
                ("files", (img.name, img.getvalue(), img.type or "image/jpeg"))
                for img in uploaded_imgs
            ]
            try:
                # Give 120s per image + 60s buffer
                # Tesseract on Windows can be slow; batch OCR helps but 120s/image is safer
                per_image_timeout = max(120 * n + 60, 180)
                resp = requests.post(
                    f"{API_URL}/image/analyse",
                    files=files_payload,
                    data={"user_id": user_id, "token": token},
                    timeout=per_image_timeout
                )
                prog.progress(90)
                status.text("📊 Building Excel workbook...")
            except requests.exceptions.Timeout:
                st.error(
                    f"❌ Request timed out after {per_image_timeout}s. "
                    "Try uploading one image at a time, or check that Tesseract-OCR is installed correctly on the server."
                )
                return
            except Exception as e:
                st.error(f"❌ Request failed: {e}")
                return

            prog.progress(100)
            status.text("✅ Done!")

            if resp.status_code != 200:
                st.error(f"❌ API error (HTTP {resp.status_code}): {resp.text[:300]}")
                return

            result = resp.json()

            # Stats
            c1, c2 = st.columns(2)
            c1.metric("Images Processed",    result.get("file_count",  0))
            c2.metric("Excel Sheets Created", result.get("sheet_count", 0))

            # Summary
            st.markdown("---")
            st.subheader("📝 Extraction Summary")
            with st.expander("View analysis details", expanded=True):
                st.markdown(result.get("summary", "No summary."))

            # Excel download
            excel_b64 = result.get("excel_b64", "")
            if excel_b64:
                excel_bytes = base64.b64decode(excel_b64)
                st.markdown("---")
                st.success(
                    f"✅ Excel ready — {result.get('sheet_count', 0)} sheet(s), "
                    "one per detected table."
                )
                st.download_button(
                    label="📥 Download Excel File",
                    data=excel_bytes,
                    file_name="image_rag_tables.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            else:
                st.warning("⚠️ Excel not generated. Make sure tesseract is installed.")

# =====================================================
# PAGE: SQL
# =====================================================

def show_sql():
    user_id = st.session_state["username"]
    page_header("🗄️", "Structured Data (SQL)", "Run direct SQL or ask in plain English — auto-converted to SQL", "section-sql")

    if st.button("🔎 View Database Schema", key="btn_schema"):
        try:
            r = requests.get(f"{API_URL}/schema", headers=auth_headers())
            if r.status_code == 200:
                st.json(r.json())
            else:
                st.error(f"❌ Schema fetch failed (HTTP {r.status_code}): {r.text[:200]}")
        except Exception as e:
            st.error(f"❌ Cannot connect to API: {e}")

    sql_query = st.text_area("Enter a SELECT query or plain English question", height=100, key="sql_input")

    if st.button("▶️ Run", key="btn_sql_run") and sql_query:
        prog = st.progress(0); status = st.empty()
        status.text("Analyzing..."); prog.progress(20)
        try:
            if sql_query.strip().lower().startswith("select"):
                r = requests.post(f"{API_URL}/sql", json={"query": sql_query}, headers=auth_headers())
                if r.status_code != 200:
                    st.error(f"❌ API error (HTTP {r.status_code}): {r.text[:300]}")
                    return
                result = r.json()
                prog.progress(100); status.text("✅ Done")
            else:
                status.text("Converting to SQL..."); prog.progress(50)
                r = requests.post(f"{API_URL}/nl_to_sql", json={"question": sql_query}, headers=auth_headers())
                if r.status_code != 200:
                    st.error(f"❌ NL→SQL error (HTTP {r.status_code}): {r.text[:300]}")
                    return
                resp_data = r.json()
                st.markdown("**Generated SQL:**")
                st.code(resp_data.get("generated_sql", ""), language="sql")
                result = resp_data.get("result", {})
                prog.progress(100); status.text("✅ Done")
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to the API.")
            return
        except requests.exceptions.JSONDecodeError:
            st.error("❌ API returned unexpected response. Check API logs.")
            return
        except Exception as e:
            st.error(f"❌ Error: {e}")
            return

        st.markdown(f"**Query:** {sql_query}")
        if "error" in result:
            st.error(f"❌ SQL Error: {result['error']}")
        elif "columns" not in result or "rows" not in result:
            st.warning("⚠️ No results returned.")
        else:
            df = pd.DataFrame(result["rows"], columns=result["columns"])
            st.dataframe(df, use_container_width=True)
            st.caption(f"✅ {len(df)} row(s) returned")

            charts = []
            if "customer" in df.columns and "revenue" in df.columns:
                st.subheader("Revenue by Customer")
                rev = df.groupby("customer")["revenue"].sum()
                fig1, ax1 = plt.subplots()
                rev.plot(kind="bar", ax=ax1); ax1.set_ylabel("Revenue")
                plt.xticks(rotation=45, ha="right"); plt.tight_layout()
                st.pyplot(fig1); charts.append(fig1)
            if "region" in df.columns and "revenue" in df.columns:
                st.subheader("Revenue by Region")
                reg = df.groupby("region")["revenue"].sum()
                fig2, ax2 = plt.subplots()
                ax2.pie(reg, labels=reg.index, autopct="%1.1f%%")
                st.pyplot(fig2); charts.append(fig2)

            try:
                buf = BytesIO()
                doc = SimpleDocTemplate(buf)
                elements = [Paragraph("SQL Result", getSampleStyleSheet()["Heading1"]), Spacer(1, 12)]
                tdata = [df.columns.tolist()] + [[str(v) for v in row] for row in df.values.tolist()]
                t = Table(tdata)
                t.setStyle([("BACKGROUND",(0,0),(-1,0),colors.grey),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("GRID",(0,0),(-1,-1),0.5,colors.black),
                            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.lightgrey])])
                elements.append(t); elements.append(Spacer(1,20))
                for fig in charts:
                    ib = BytesIO(); fig.savefig(ib, format="png", bbox_inches="tight"); ib.seek(0)
                    elements.append(Image(ib, width=5*inch, height=3*inch)); elements.append(Spacer(1,20))
                doc.build(elements); buf.seek(0)
                st.download_button("📥 Download PDF Report", data=buf,
                                   file_name="sql_result.pdf", mime="application/pdf")
            except Exception as e:
                st.warning(f"PDF export failed: {e}")

# =====================================================
# PAGE: AGENT
# =====================================================

def show_agent():
    user_id = st.session_state["username"]
    page_header("🤖", "Agent Smart Router", "Automatically routes your question to SQL, RAG (docs/web/YouTube), or both", "section-agent")

    category = st.text_input("Category filter (optional)", key="agent_cat")
    agent_q  = st.text_input("Ask the agent anything", key="agent_q")

    if st.button("🚀 Ask Agent", key="btn_agent") and agent_q:
        prog = st.progress(0); status = st.empty()
        status.text("🧠 Classifying..."); prog.progress(15)
        try:
            resp = requests.post(
                f"{API_URL}/agent",
                json={"user_id": user_id, "question": agent_q,
                      "category": category if category else None},
                headers=auth_headers()
            )
        except Exception as e:
            st.error(f"❌ {e}"); return

        prog.progress(100); status.text("✅ Done")
        data  = resp.json()
        route = data.get("route", "—")

        badge_color = {"SQL": "🟦", "RAG": "🟩", "BOTH": "🟧"}.get(route, "⬜")
        st.info(f"{badge_color} **Routed to: {route}**")
        st.markdown(f"**Question:** {agent_q}")

        if data.get("generated_sql"):
            st.markdown("**Generated SQL:**")
            st.code(data["generated_sql"], language="sql")
        if data.get("sql_result") and "rows" in data["sql_result"]:
            st.markdown("**SQL Result:**")
            st.dataframe(pd.DataFrame(data["sql_result"]["rows"],
                                      columns=data["sql_result"]["columns"]), use_container_width=True)
        if data.get("rag_result"):
            st.markdown("**RAG Answer (docs / web / YouTube):**")
            st.write(data["rag_result"])
        if data.get("combined_answer"):
            st.markdown("### 🔀 Combined Answer:")
            st.success(data["combined_answer"])

# =====================================================
# PAGE: SYSTEM MONITORING
# =====================================================

def show_monitoring():
    page_header("🖥️", "System Monitoring", "Real-time health check — CPU, RAM, disk, service status", "section-mon")

    if st.button("🔍 Check System Health", key="btn_health"):
        prog = st.progress(0); status = st.empty()
        status.text("📡 Pinging services..."); prog.progress(40)
        try:
            h_resp = requests.get(f"{API_URL}/health", timeout=10)
        except Exception as e:
            st.error(f"❌ Cannot reach API: {e}"); return
        prog.progress(100); status.text("✅ Health check complete")
        if h_resp.status_code == 200:
            h = h_resp.json()
            st.success(f"✅ Status: **OK** — Uptime: {h['uptime']}")
            svc = h.get("services", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("LLM (Ollama)",  f"{'🟢' if svc.get('llm')=='ok' else '🔴'} {svc.get('llm')}")
            c2.metric("ChromaDB",      f"{'🟢' if svc.get('chromadb')=='ok' else '🔴'} {svc.get('chromadb')}")
            c3.metric("SQLite",        f"{'🟢' if svc.get('sqlite')=='ok' else '🔴'} {svc.get('sqlite')}")
            sys_d = h.get("system", {})
            r1, r2, r3 = st.columns(3)
            r1.metric("CPU", f"{sys_d.get('cpu_percent',0)}%")
            r2.metric("Memory", f"{sys_d.get('memory_used_gb',0)}/{sys_d.get('memory_total_gb',0)} GB",
                      delta=f"{sys_d.get('memory_percent',0)}% used")
            r3.metric("Disk",   f"{sys_d.get('disk_used_gb',0)}/{sys_d.get('disk_total_gb',0)} GB",
                      delta=f"{sys_d.get('disk_percent',0)}% used")
            dat = h.get("data", {})
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("ChromaDB Collections", dat.get("chroma_collections", 0))
            d2.metric("Total Indexed Docs",   dat.get("chroma_total_documents", 0))
            d3.metric("SQL Sales Rows",        dat.get("sqlite_sales_rows", 0))
            d4.metric("Registered Users",      dat.get("registered_users", 0))
            st.caption(f"Last checked: {h.get('checked_at','—')}")

# =====================================================
# PAGE: PASSWORD RESET
# =====================================================

def show_password():
    page_header("🔑", "Change My Password", "Update your account password securely", "section-pw")

    with st.form("form_change_pw"):
        cp_current = st.text_input("Current Password", type="password")
        cp_new     = st.text_input("New Password (min 6 chars)", type="password")
        cp_confirm = st.text_input("Confirm New Password", type="password")
        submitted  = st.form_submit_button("🔒 Update Password")

    if submitted:
        if not cp_current or not cp_new or not cp_confirm:
            st.warning("All fields are required.")
        elif cp_new != cp_confirm:
            st.error("❌ New passwords do not match.")
        elif len(cp_new) < 6:
            st.error("❌ New password must be at least 6 characters.")
        else:
            resp = requests.post(
                f"{API_URL}/auth/change_password",
                json={"current_password": cp_current, "new_password": cp_new},
                headers=auth_headers()
            )
            if resp.status_code == 200:
                st.success("✅ Password changed! Please log in again.")
                do_logout()
                st.rerun()
            else:
                st.error(f"❌ {resp.json().get('detail', 'Failed to change password.')}")

# =====================================================
# PAGE: ADMIN PANEL
# =====================================================

def show_admin():
    user_id = st.session_state["username"]
    page_header("🛡️", "Admin Panel", "User management — only visible to admin accounts", "section-admin")

    tab1, tab2, tab3, tab4 = st.tabs(["👥 All Users", "➕ Add User", "🗑️ Delete User", "🔑 Reset Password"])

    with tab1:
        st.subheader("All Registered Users")
        if st.button("🔄 Refresh", key="btn_admin_refresh"):
            st.session_state.pop("admin_users", None)
        if "admin_users" not in st.session_state:
            ar = requests.get(f"{API_URL}/auth/users", headers=auth_headers())
            st.session_state["admin_users"] = ar.json().get("users", []) if ar.status_code == 200 else []
        users = st.session_state.get("admin_users", [])
        if users:
            df = pd.DataFrame(users)[["id", "username", "email", "role", "created_at"]]
            df.columns = ["ID", "Username", "Email", "Role", "Created At"]
            st.dataframe(df, use_container_width=True)
            st.caption(f"Total: **{len(users)}** users")
        else:
            st.info("No users found.")

    with tab2:
        st.subheader("Add New User")
        nu = st.text_input("Username", key="admin_nu")
        ne = st.text_input("Email", key="admin_ne")
        np = st.text_input("Password", type="password", key="admin_np")
        nr = st.selectbox("Role", ["user", "admin"], key="admin_nr")
        if st.button("➕ Create User", key="btn_admin_create"):
            if not nu or not ne or not np:
                st.warning("All fields required.")
            elif len(nu) < 3:
                st.error("Username too short.")
            elif len(np) < 6:
                st.error("Password too short.")
            else:
                resp = requests.post(f"{API_URL}/auth/admin/add_user",
                                     json={"username": nu, "email": ne, "password": np, "role": nr},
                                     headers=auth_headers())
                if resp.status_code == 200:
                    st.success(f"✅ User **{nu}** created.")
                    st.session_state.pop("admin_users", None)
                else:
                    st.error(f"❌ {resp.json().get('detail', 'Failed.')}")

    with tab3:
        st.subheader("Delete a User")
        st.warning("⚠️ This permanently deletes the user account.")
        ar = requests.get(f"{API_URL}/auth/users", headers=auth_headers())
        all_users = ar.json().get("users", []) if ar.status_code == 200 else []
        deletable = [u["username"] for u in all_users if u["username"] != user_id]
        if not deletable:
            st.info("No other users to delete.")
        else:
            del_target = st.selectbox("Select user", deletable, key="admin_del_target")
            if "confirm_del_user" not in st.session_state:
                st.session_state["confirm_del_user"] = False
            if not st.session_state["confirm_del_user"]:
                if st.button(f"🗑️ Delete '{del_target}'", key="btn_del_req"):
                    st.session_state["confirm_del_user"] = True; st.rerun()
            else:
                st.error(f"🚨 Permanently delete **{del_target}**?")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("✅ Yes", key="btn_del_confirm"):
                        resp = requests.delete(f"{API_URL}/auth/admin/delete_user",
                                               json={"username": del_target}, headers=auth_headers())
                        if resp.status_code == 200:
                            st.success(f"✅ Deleted '{del_target}'.")
                            st.session_state["confirm_del_user"] = False
                            st.session_state.pop("admin_users", None); st.rerun()
                        else:
                            st.error(f"❌ {resp.json().get('detail', 'Failed.')}")
                            st.session_state["confirm_del_user"] = False
                with c2:
                    if st.button("❌ Cancel", key="btn_del_cancel"):
                        st.session_state["confirm_del_user"] = False; st.rerun()

    with tab4:
        st.subheader("Reset User Password")
        ar2 = requests.get(f"{API_URL}/auth/users", headers=auth_headers())
        targets = [u["username"] for u in ar2.json().get("users", [])] if ar2.status_code == 200 else []
        if not targets:
            st.info("No users found.")
        else:
            rt  = st.selectbox("Select user", targets, key="admin_reset_target")
            rp  = st.text_input("New Password", type="password", key="admin_reset_pw")
            rc  = st.text_input("Confirm Password", type="password", key="admin_reset_confirm")
            if st.button("🔑 Reset Password", key="btn_admin_reset_pw"):
                if not rp or not rc:
                    st.warning("Both fields required.")
                elif rp != rc:
                    st.error("❌ Passwords don't match.")
                elif len(rp) < 6:
                    st.error("❌ Too short.")
                else:
                    resp = requests.post(f"{API_URL}/auth/admin/reset_password",
                                         json={"username": rt, "new_password": rp},
                                         headers=auth_headers())
                    if resp.status_code == 200:
                        st.success(f"✅ Password reset for **{rt}**.")
                    else:
                        st.error(f"❌ {resp.json().get('detail', 'Reset failed.')}")

# =====================================================
# ROUTER
# =====================================================

if st.session_state["token"] is None:
    show_auth_screen()
else:
    page = st.session_state.get("page", "home")
    if   page == "home":       show_home()
    elif page == "doc_rag":    show_doc_rag()
    elif page == "web_rag":    show_web_rag()
    elif page == "yt_rag":     show_yt_rag()
    elif page == "img_rag":    show_img_rag()
    elif page == "sql":        show_sql()
    elif page == "agent":      show_agent()
    elif page == "monitoring": show_monitoring()
    elif page == "password":   show_password()
    elif page == "admin":      show_admin()
    else:                      show_home()
