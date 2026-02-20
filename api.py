from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import chromadb
import sqlite3
import os
import json
import io
import uuid
import psutil
import bcrypt
import jwt
import requests as http_requests
import re
import base64
from datetime import datetime, timedelta
from pypdf import PdfReader

from bs4 import BeautifulSoup
from youtube_transcript_api import YouTubeTranscriptApi

from llama_index.core import VectorStoreIndex, Document
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters, FilterOperator, FilterCondition
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# =====================================================
# LOCAL MODELS ONLY
# =====================================================

LOCAL_LLM = Ollama(
    model="phi3:mini",
    base_url="http://127.0.0.1:11434",
    request_timeout=180.0,
    additional_kwargs={"num_ctx": 4096},
)

LOCAL_EMBED = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url="http://127.0.0.1:11434",
)

print("LLM MODEL BEING USED:", LOCAL_LLM.model)

app = FastAPI()
chroma_client = chromadb.PersistentClient(path="chroma_db")
security = HTTPBearer()
APP_START_TIME = datetime.now()

# =====================================================
# AUTH CONFIG
# =====================================================

JWT_SECRET       = os.environ.get("JWT_SECRET", "enterprise-ai-secret-key-change-in-prod")
JWT_ALGO         = "HS256"
JWT_EXPIRY_HOURS = 8

# =====================================================
# AUTH HELPERS
# =====================================================

def init_user_table():
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            username   TEXT    UNIQUE NOT NULL,
            email      TEXT    UNIQUE NOT NULL,
            password   TEXT    NOT NULL,
            role       TEXT    NOT NULL DEFAULT 'user',
            created_at TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_user_table()

def get_user_by_username(username: str):
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, email, password, role FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {"id": row[0], "username": row[1], "email": row[2], "password": row[3], "role": row[4]}
    return None

def get_user_by_email(email: str):
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, email, password, role FROM users WHERE email = ?", (email,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {"id": row[0], "username": row[1], "email": row[2], "password": row[3], "role": row[4]}
    return None

def create_user(username: str, email: str, password: str, role: str = "user"):
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO users (username, email, password, role, created_at) VALUES (?, ?, ?, ?, ?)",
        (username, email, hashed, role, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())

def create_token(username: str, role: str) -> str:
    payload = {
        "sub": username,
        "role": role,
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXPIRY_HOURS)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGO)

def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired. Please log in again.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token.")

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    return decode_token(credentials.credentials)

# =====================================================
# AUTH ENDPOINTS
# =====================================================

class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str

class LoginRequest(BaseModel):
    username: str
    password: str

@app.post("/auth/register")
def register(request: RegisterRequest):
    if len(request.username.strip()) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters.")
    if len(request.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if get_user_by_username(request.username):
        raise HTTPException(status_code=400, detail="Username already taken.")
    if get_user_by_email(request.email):
        raise HTTPException(status_code=400, detail="Email already registered.")
    create_user(request.username.strip(), request.email.strip(), request.password)
    return {"status": "Account created successfully. You can now log in."}

@app.post("/auth/login")
def login(request: LoginRequest):
    user = get_user_by_username(request.username)
    if not user or not verify_password(request.password, user["password"]):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = create_token(user["username"], user["role"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": user["username"],
        "role": user["role"],
        "expires_in_hours": JWT_EXPIRY_HOURS
    }

@app.get("/auth/me")
def get_me(current_user: dict = Depends(get_current_user)):
    user = get_user_by_username(current_user["sub"])
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    return {"username": user["username"], "email": user["email"], "role": user["role"]}

@app.get("/auth/users")
def list_users(current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, email, role, created_at FROM users ORDER BY id")
    rows = cursor.fetchall()
    conn.close()
    return {"users": [
        {"id": r[0], "username": r[1], "email": r[2], "role": r[3], "created_at": r[4]}
        for r in rows
    ]}

@app.post("/auth/admin/add_user")
def admin_add_user(request: RegisterRequest, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    if len(request.username.strip()) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters.")
    if len(request.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if get_user_by_username(request.username):
        raise HTTPException(status_code=400, detail="Username already taken.")
    if get_user_by_email(request.email):
        raise HTTPException(status_code=400, detail="Email already registered.")
    create_user(request.username.strip(), request.email.strip(), request.password)
    return {"status": f"User '{request.username}' created successfully."}

class DeleteUserRequest(BaseModel):
    username: str

@app.delete("/auth/admin/delete_user")
def admin_delete_user(request: DeleteUserRequest, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    if request.username == current_user["sub"]:
        raise HTTPException(status_code=400, detail="You cannot delete your own account.")
    user = get_user_by_username(request.username)
    if not user:
        raise HTTPException(status_code=404, detail=f"User '{request.username}' not found.")
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM users WHERE username = ?", (request.username,))
    conn.commit()
    conn.close()
    return {"status": f"User '{request.username}' deleted successfully."}

class AdminResetPasswordRequest(BaseModel):
    username: str
    new_password: str

@app.post("/auth/admin/reset_password")
def admin_reset_password(request: AdminResetPasswordRequest, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    if len(request.new_password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    user = get_user_by_username(request.username)
    if not user:
        raise HTTPException(status_code=404, detail=f"User '{request.username}' not found.")
    hashed = bcrypt.hashpw(request.new_password.encode(), bcrypt.gensalt()).decode()
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute("UPDATE users SET password = ? WHERE username = ?", (hashed, request.username))
    conn.commit()
    conn.close()
    return {"status": f"Password reset for '{request.username}' successfully."}

class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

@app.post("/auth/change_password")
def change_password(request: ChangePasswordRequest, current_user: dict = Depends(get_current_user)):
    user = get_user_by_username(current_user["sub"])
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    if not verify_password(request.current_password, user["password"]):
        raise HTTPException(status_code=401, detail="Current password is incorrect.")
    if len(request.new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters.")
    if request.current_password == request.new_password:
        raise HTTPException(status_code=400, detail="New password must be different from current password.")
    hashed = bcrypt.hashpw(request.new_password.encode(), bcrypt.gensalt()).decode()
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute("UPDATE users SET password = ? WHERE username = ?", (hashed, current_user["sub"]))
    conn.commit()
    conn.close()
    return {"status": "Password changed successfully. Please log in again."}

# =====================================================
# VECTOR STORE
# =====================================================

def get_user_index(user_id: str):
    collection = chroma_client.get_or_create_collection(name=f"user_{user_id}_collection")
    vector_store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=LOCAL_EMBED)

# =====================================================
# MEMORY
# =====================================================

def load_memory(user_id):
    os.makedirs("memory", exist_ok=True)
    path = f"memory/user_{user_id}.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return []

def save_memory(user_id, history):
    os.makedirs("memory", exist_ok=True)
    path = f"memory/user_{user_id}.json"
    with open(path, "w") as f:
        json.dump(history, f, indent=2)

# =====================================================
# REGISTRY HELPERS
# =====================================================

def load_registry(user_id: str, registry_type: str) -> list:
    os.makedirs("memory", exist_ok=True)
    path = f"memory/user_{user_id}_{registry_type}.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return []

def save_registry(user_id: str, registry_type: str, registry: list):
    os.makedirs("memory", exist_ok=True)
    path = f"memory/user_{user_id}_{registry_type}.json"
    with open(path, "w") as f:
        json.dump(registry, f, indent=2)

# =====================================================
# DOCUMENT UPLOAD
# =====================================================

@app.post("/upload")
async def upload_document(
    user_id: str = Form(...),
    category: str = Form(...),
    file: UploadFile = File(...),
    token: str = Form(...)
):
    payload = decode_token(token)
    if payload["sub"] != user_id and payload.get("role") != "admin":
        raise HTTPException(status_code=403, detail="You can only upload to your own user space.")

    content    = await file.read()
    orig_fname = file.filename          # preserve original case for metadata
    fname      = orig_fname.lower()     # lowercase only for extension detection

    # ── Save raw file to disk so re-index can work later ──
    save_dir = os.path.join("uploads", user_id)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, orig_fname), "wb") as fh:
        fh.write(content)

    if fname.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    elif fname.endswith(".xlsx") or fname.endswith(".xls"):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(io.BytesIO(content), data_only=True)
            text_parts = []
            for sheet in wb.worksheets:
                text_parts.append(f"=== Sheet: {sheet.title} ===")
                for row in sheet.iter_rows(values_only=True):
                    row_text = "\t".join(str(cell) if cell is not None else "" for cell in row)
                    if row_text.strip():
                        text_parts.append(row_text)
            text = "\n".join(text_parts)
        except Exception as e:
            return {"error": f"Failed to parse Excel file: {str(e)}"}
    elif fname.endswith(".csv"):
        try:
            import csv
            decoded = content.decode("utf-8", errors="replace")
            reader_csv = csv.reader(decoded.splitlines())
            rows = ["\t".join(row) for row in reader_csv]
            text = "\n".join(rows)
        except Exception as e:
            return {"error": f"Failed to parse CSV file: {str(e)}"}
    else:
        try:
            text = content.decode("utf-8")
        except Exception:
            return {"error": "Unsupported file type. Please upload PDF, Excel (.xlsx/.xls), CSV, or TXT files."}

    document = Document(
        text=text,
        metadata={
            "filename":    orig_fname,   # EXACT original filename — critical for filtering
            "category":    category,
            "source_type": "file",
            "user_id":     user_id,
        },
    )
    index = get_user_index(user_id)
    index.insert(document)

    registry = load_registry(user_id, "files")
    # Avoid duplicate registry entries (if re-uploading same file)
    registry = [f for f in registry if f["filename"] != orig_fname]
    registry.append({
        "file_id":     str(uuid.uuid4()),
        "filename":    orig_fname,
        "category":    category,
        "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    save_registry(user_id, "files", registry)
    return {"status": "Document indexed successfully"}

@app.get("/files/{user_id}")
def list_files(user_id: str, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    return {"files": load_registry(user_id, "files")}

class DeleteRequest(BaseModel):
    user_id: str
    file_id: str

@app.delete("/files/delete")
def delete_file(request: DeleteRequest, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    registry = load_registry(request.user_id, "files")
    target = next((f for f in registry if f["file_id"] == request.file_id), None)
    if not target:
        return {"error": f"File ID '{request.file_id}' not found."}
    try:
        collection = chroma_client.get_or_create_collection(name=f"user_{request.user_id}_collection")
        results = collection.get(where={"filename": target["filename"]})
        if results and results.get("ids"):
            collection.delete(ids=results["ids"])
    except Exception as e:
        return {"error": f"Failed to remove from vector store: {str(e)}"}
    save_registry(request.user_id, "files", [f for f in registry if f["file_id"] != request.file_id])
    return {"status": f"File '{target['filename']}' deleted successfully."}


class ReindexRequest(BaseModel):
    user_id: str
    file_id: str   # specific file, or "ALL" to reindex everything

@app.post("/files/reindex")
async def reindex_file(request: ReindexRequest, current_user: dict = Depends(get_current_user)):
    """
    Re-index one or all already-uploaded files from disk back into ChromaDB.
    This is needed when ChromaDB was wiped/moved but the file registry still exists,
    OR when the filename metadata wasn't stored correctly by LlamaIndex on first index.
    Files are stored on disk under uploads/{user_id}/ during original upload.
    Since we don't persist raw file bytes on disk, we re-read from the registry
    and re-insert the same metadata — BUT we read the actual content from
    a saved copy if available, otherwise report which files need re-upload.
    """
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")

    registry = load_registry(request.user_id, "files")
    if not registry:
        return {"error": "No files in registry to reindex."}

    # Determine which files to process
    if request.file_id == "ALL":
        targets = registry
    else:
        targets = [f for f in registry if f["file_id"] == request.file_id]
        if not targets:
            return {"error": f"File ID '{request.file_id}' not found in registry."}

    collection = chroma_client.get_or_create_collection(name=f"user_{request.user_id}_collection")
    results_summary = []

    for file_rec in targets:
        fname    = file_rec["filename"]
        category = file_rec.get("category", "general")

        # ── Try to find saved file bytes ──
        # We save uploaded files under uploads/{user_id}/{filename}
        save_dir  = os.path.join("uploads", request.user_id)
        file_path = os.path.join(save_dir, fname)

        if not os.path.exists(file_path):
            results_summary.append({
                "filename": fname,
                "status": "skipped",
                "reason": "File not found on disk — please re-upload it."
            })
            continue

        try:
            with open(file_path, "rb") as fh:
                content = fh.read()

            fname_lower = fname.lower()
            if fname_lower.endswith(".pdf"):
                from pypdf import PdfReader as _PR
                reader = _PR(io.BytesIO(content))
                text = ""
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
            elif fname_lower.endswith((".xlsx", ".xls")):
                import openpyxl
                wb = openpyxl.load_workbook(io.BytesIO(content), data_only=True)
                parts = []
                for sheet in wb.worksheets:
                    parts.append(f"=== Sheet: {sheet.title} ===")
                    for row in sheet.iter_rows(values_only=True):
                        row_text = "\t".join(str(c) if c is not None else "" for c in row)
                        if row_text.strip():
                            parts.append(row_text)
                text = "\n".join(parts)
            elif fname_lower.endswith(".csv"):
                import csv as _csv
                decoded = content.decode("utf-8", errors="replace")
                rows = ["\t".join(r) for r in _csv.reader(decoded.splitlines())]
                text = "\n".join(rows)
            else:
                text = content.decode("utf-8", errors="replace")

            if not text.strip():
                results_summary.append({"filename": fname, "status": "skipped", "reason": "Empty text extracted."})
                continue

            # Delete old chunks for this file first (clean re-index)
            try:
                old = collection.get(where={"filename": fname}, include=[])
                if old.get("ids"):
                    collection.delete(ids=old["ids"])
            except Exception:
                pass  # OK if nothing to delete

            # Re-insert via LlamaIndex
            from llama_index.core import Document as _Doc
            document = _Doc(
                text=text,
                metadata={"filename": fname, "category": category,
                           "source_type": "file", "user_id": request.user_id}
            )
            index = get_user_index(request.user_id)
            index.insert(document)

            results_summary.append({"filename": fname, "status": "reindexed", "category": category})

        except Exception as e:
            results_summary.append({"filename": fname, "status": "error", "reason": str(e)})

    ok_count   = sum(1 for r in results_summary if r["status"] == "reindexed")
    skip_count = sum(1 for r in results_summary if r["status"] == "skipped")
    err_count  = sum(1 for r in results_summary if r["status"] == "error")

    return {
        "summary": f"Reindexed {ok_count}, skipped {skip_count}, errors {err_count}",
        "details": results_summary
    }


@app.get("/debug/collection/{user_id}")
def debug_collection(user_id: str, current_user: dict = Depends(get_current_user)):
    """
    Inspect what is ACTUALLY stored in ChromaDB for this user.
    Shows the first 5 items per source_type so you can verify metadata keys/values.
    Useful for diagnosing why filename filters aren't matching.
    """
    if current_user["sub"] != user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    try:
        collection = chroma_client.get_or_create_collection(name=f"user_{user_id}_collection")
        total = collection.count()

        # Get first 50 items to sample
        sample = collection.get(include=["metadatas", "documents"], limit=50)
        metas = sample.get("metadatas", [])
        docs  = sample.get("documents", [])
        ids   = sample.get("ids", [])

        # Group by source_type
        by_source: dict = {}
        for i, meta in enumerate(metas):
            st = meta.get("source_type", "unknown")
            if st not in by_source:
                by_source[st] = []
            if len(by_source[st]) < 5:  # show max 5 per source type
                by_source[st].append({
                    "id": ids[i] if i < len(ids) else "?",
                    "metadata_keys": list(meta.keys()),
                    "filename": meta.get("filename", "NOT_FOUND"),
                    "category": meta.get("category", "NOT_FOUND"),
                    "source_type": meta.get("source_type", "NOT_FOUND"),
                    "user_id": meta.get("user_id", "NOT_FOUND"),
                    "has_node_content": "_node_content" in meta,
                    "text_preview": (docs[i][:100] if i < len(docs) else "")
                })

        return {
            "total_items": total,
            "collection_name": f"user_{user_id}_collection",
            "sample_by_source": by_source,
            "note": "If 'filename' shows NOT_FOUND, LlamaIndex is not storing it as top-level metadata."
        }
    except Exception as e:
        return {"error": str(e)}


# =====================================================
# WEB LINK INGESTION
# =====================================================

def extract_web_text(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = http_requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text

def get_page_title(url: str) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = http_requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        title = soup.find("title")
        return title.text.strip() if title else url
    except Exception:
        return url

class WebLinkRequest(BaseModel):
    user_id: str
    url: str
    category: str

@app.post("/weblinks/add")
def add_web_link(request: WebLinkRequest, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    registry = load_registry(request.user_id, "weblinks")
    if any(item["url"] == request.url for item in registry):
        return {"error": "This URL has already been added."}
    try:
        text = extract_web_text(request.url)
    except Exception as e:
        return {"error": f"Failed to fetch URL: {str(e)}"}
    if not text or len(text.strip()) < 100:
        return {"error": "Page content is too short or could not be extracted."}
    title = get_page_title(request.url)
    document = Document(
        text=text,
        metadata={"url": request.url, "title": title, "category": request.category, "source_type": "weblink", "user_id": request.user_id},
    )
    index = get_user_index(request.user_id)
    index.insert(document)
    registry.append({
        "link_id": str(uuid.uuid4()),
        "url": request.url,
        "title": title,
        "category": request.category,
        "added_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    save_registry(request.user_id, "weblinks", registry)
    return {"status": f"Web page '{title}' indexed successfully.", "title": title}

@app.get("/weblinks/{user_id}")
def list_web_links(user_id: str, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    return {"weblinks": load_registry(user_id, "weblinks")}

class DeleteLinkRequest(BaseModel):
    user_id: str
    link_id: str

@app.delete("/weblinks/delete")
def delete_web_link(request: DeleteLinkRequest, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    registry = load_registry(request.user_id, "weblinks")
    target = next((item for item in registry if item["link_id"] == request.link_id), None)
    if not target:
        return {"error": "Link ID not found."}
    try:
        collection = chroma_client.get_or_create_collection(name=f"user_{request.user_id}_collection")
        results = collection.get(where={"url": target["url"]})
        if results and results.get("ids"):
            collection.delete(ids=results["ids"])
    except Exception as e:
        return {"error": f"Failed to remove from vector store: {str(e)}"}
    save_registry(request.user_id, "weblinks", [item for item in registry if item["link_id"] != request.link_id])
    return {"status": f"Web link '{target['title']}' removed successfully."}

# =====================================================
# YOUTUBE LINK INGESTION
# =====================================================

def extract_youtube_id(url: str) -> str | None:
    patterns = [r"(?:v=|\/)([0-9A-Za-z_-]{11})", r"youtu\.be\/([0-9A-Za-z_-]{11})", r"embed\/([0-9A-Za-z_-]{11})"]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def fetch_youtube_transcript(video_id: str) -> str:
    try:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id)
        return " ".join([entry.text for entry in transcript])
    except Exception:
        pass
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        return " ".join([entry["text"] for entry in transcript_list])
    except Exception as e:
        raise Exception(str(e))

def get_youtube_title(video_id: str) -> str:
    try:
        resp = http_requests.get(
            f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
            timeout=10
        )
        if resp.status_code == 200:
            return resp.json().get("title", video_id)
    except Exception:
        pass
    return video_id

class YouTubeLinkRequest(BaseModel):
    user_id: str
    url: str
    category: str

@app.post("/youtubelinks/add")
def add_youtube_link(request: YouTubeLinkRequest, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    video_id = extract_youtube_id(request.url)
    if not video_id:
        return {"error": "Could not extract a valid YouTube video ID from the URL."}
    registry = load_registry(request.user_id, "youtubelinks")
    if any(item["video_id"] == video_id for item in registry):
        return {"error": "This YouTube video has already been added."}
    try:
        transcript_text = fetch_youtube_transcript(video_id)
    except Exception as e:
        return {"error": f"Could not fetch transcript: {str(e)}. The video may have no captions."}
    if not transcript_text or len(transcript_text.strip()) < 50:
        return {"error": "Transcript is empty or too short to index."}
    title = get_youtube_title(video_id)
    document = Document(
        text=transcript_text,
        metadata={"url": request.url, "video_id": video_id, "title": title, "category": request.category, "source_type": "youtube", "user_id": request.user_id},
    )
    index = get_user_index(request.user_id)
    index.insert(document)
    registry.append({
        "link_id": str(uuid.uuid4()),
        "video_id": video_id,
        "url": request.url,
        "title": title,
        "category": request.category,
        "added_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    save_registry(request.user_id, "youtubelinks", registry)
    return {"status": f"YouTube video '{title}' transcript indexed successfully.", "title": title}

@app.get("/youtubelinks/{user_id}")
def list_youtube_links(user_id: str, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    return {"youtubelinks": load_registry(user_id, "youtubelinks")}

class DeleteYTRequest(BaseModel):
    user_id: str
    link_id: str

@app.delete("/youtubelinks/delete")
def delete_youtube_link(request: DeleteYTRequest, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    registry = load_registry(request.user_id, "youtubelinks")
    target = next((item for item in registry if item["link_id"] == request.link_id), None)
    if not target:
        return {"error": "Link ID not found."}
    try:
        collection = chroma_client.get_or_create_collection(name=f"user_{request.user_id}_collection")
        results = collection.get(where={"video_id": target["video_id"]})
        if results and results.get("ids"):
            collection.delete(ids=results["ids"])
    except Exception as e:
        return {"error": f"Failed to remove from vector store: {str(e)}"}
    save_registry(request.user_id, "youtubelinks", [item for item in registry if item["link_id"] != request.link_id])
    return {"status": f"YouTube link '{target['title']}' removed successfully."}

# =====================================================
# SQL CORE ENGINE
# =====================================================

def run_sql_query(query: str):
    query = query.strip().rstrip(";")
    if not query.lower().startswith("select"):
        return {"error": "Only SELECT queries are allowed."}
    try:
        conn = sqlite3.connect("enterprise.db")
        cursor = conn.cursor()
        cursor.execute(query)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        conn.close()
        return {"columns": columns, "rows": rows}
    except Exception as e:
        return {"error": str(e)}

def get_schema():
    conn = sqlite3.connect("enterprise.db")
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    schema = {}
    for table in tables:
        table_name = table[0]
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        schema[table_name] = [col[1] for col in columns]
    conn.close()
    return schema

@app.get("/schema")
def view_schema(current_user: dict = Depends(get_current_user)):
    return get_schema()

# ── FIXED: single /sql route with proper model ──
class SQLRequest(BaseModel):
    query: str

@app.post("/sql")
def execute_sql(request: SQLRequest, current_user: dict = Depends(get_current_user)):
    return run_sql_query(request.query)

class NLRequest(BaseModel):
    question: str

@app.post("/nl_to_sql")
def nl_to_sql(request: NLRequest, current_user: dict = Depends(get_current_user)):
    schema = get_schema()
    prompt = f"""
You are a SQLite SQL generator.

Database Schema:
{schema}

Convert the following question into a valid SQLite SELECT query.
Return ONLY SQL. Do NOT explain.

Question:
{request.question}
"""
    sql = LOCAL_LLM.complete(prompt).text.strip()
    sql = sql.replace("```sql", "").replace("```", "").strip()
    result = run_sql_query(sql)
    return {"generated_sql": sql, "result": result}

# =====================================================
# RAG CHAT
# =====================================================

class ChatRequest(BaseModel):
    user_id: str
    message: str
    category: str | None = None

@app.post("/chat")
def chat(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    history = load_memory(request.user_id)
    index   = get_user_index(request.user_id)
    if request.category:
        filters = MetadataFilters(filters=[MetadataFilter(key="category", value=request.category, operator=FilterOperator.EQ)])
        query_engine = index.as_query_engine(llm=LOCAL_LLM, similarity_top_k=5, filters=filters)
    else:
        query_engine = index.as_query_engine(llm=LOCAL_LLM, similarity_top_k=5)
    context_turns = history[-6:] if len(history) > 6 else history
    if context_turns:
        history_context   = "\n".join([f"{t['role'].upper()}: {t['content']}" for t in context_turns])
        augmented_message = f"Conversation history:\n{history_context}\n\nNew question: {request.message}"
    else:
        augmented_message = request.message
    try:
        response      = query_engine.query(augmented_message)
        response_text = str(response)
        if not response_text or response_text.strip() in ("", "None", "Empty Response"):
            response_text = "I could not find relevant content in your indexed documents to answer this question."
    except Exception as e:
        response_text = f"Search failed: {str(e)}. Make sure you have indexed content before asking questions."
    history.append({"role": "user",      "content": request.message})
    history.append({"role": "assistant", "content": response_text})
    save_memory(request.user_id, history)
    return {"response": response_text, "history_turns": len(history) // 2}

# =====================================================
# SOURCE-SPECIFIC RAG CHAT
# =====================================================

class SourceChatRequest(BaseModel):
    user_id: str
    message: str
    source_type: str
    category: str | None = None
    filename:  str | None = None   # optional: pin to a specific file (UI use)

@app.post("/chat/source")
def chat_by_source(request: SourceChatRequest, current_user: dict = Depends(get_current_user)):
    """
    Source-specific RAG chat.

    ChromaDB filtering strategy (mirrors the working backup approach):
    - ALWAYS filter only by source_type at the ChromaDB level.
    - NEVER add filename to the ChromaDB where_clause — LlamaIndex may not
      store it in a way that ChromaDB $and can reliably match.
    - Filename / category narrowing is done in Python AFTER retrieval.
    - For smart auto-routing (multiple files, no pin), embed query → score
      each filename by chunk relevance → filter results in Python.
    """
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")

    registry_map = {"weblink": "weblinks", "youtube": "youtubelinks", "file": "files"}
    registry_key = registry_map.get(request.source_type)
    source_label = {
        "weblink": "web pages",
        "youtube": "YouTube video transcripts",
        "file":    "documents"
    }.get(request.source_type, "content")

    if registry_key:
        registry = load_registry(request.user_id, registry_key)
        if not registry:
            return {
                "response": f"You have no {source_label} indexed yet. Please add some first.",
                "history_turns": 0
            }

    source_memory_key = f"{request.user_id}_{request.source_type}"
    history = load_memory(source_memory_key)

    # ── Strip raw URLs from question (prevents phi3:mini hallucinating URL content) ──
    clean_question = re.sub(r"https?://\S+", "", request.message).strip()
    if not clean_question:
        clean_question = request.message

    try:
        collection = chroma_client.get_or_create_collection(
            name=f"user_{request.user_id}_collection"
        )

        # ── Step 1: ChromaDB WHERE clause — source_type ONLY ──
        # This is exactly what the backup did and it worked.
        # Never add filename here — ChromaDB $and + LlamaIndex metadata is unreliable.
        if request.category:
            where_clause = {"$and": [
                {"source_type": {"$eq": request.source_type}},
                {"category":    {"$eq": request.category}}
            ]}
        else:
            where_clause = {"source_type": {"$eq": request.source_type}}

        # ── Step 2: Count items matching this where_clause ──
        # IMPORTANT: use the filtered count, not collection.count() (which counts ALL)
        # ChromaDB query n_results must be <= matching items or it errors.
        count_ids = collection.get(where=where_clause, include=[])
        n_filtered = len(count_ids.get("ids", []))
        if n_filtered == 0:
            return {
                "response": (
                    f"No {source_label} content found"
                    + (f" in category '{request.category}'" if request.category else "")
                    + ". Make sure content has been indexed successfully."
                ),
                "history_turns": len(history) // 2
            }

        # ── Step 3: Embed query and retrieve semantically ranked chunks ──
        # Fetch up to 50 to ensure Python-side filename filtering has enough results
        N_FETCH = min(50, n_filtered)

        # ── Helper: extract filename robustly from ChromaDB metadata ──
        # LlamaIndex stores custom metadata as top-level fields AND also
        # embeds everything inside "_node_content" JSON.
        # We check both to be safe.
        def get_filename_from_meta(meta: dict) -> str:
            # Primary: direct top-level field
            fn = meta.get("filename", "")
            if fn:
                return fn
            # Fallback: parse _node_content JSON blob
            node_content = meta.get("_node_content", "")
            if node_content:
                try:
                    nc = json.loads(node_content)
                    fn = nc.get("metadata", {}).get("filename", "")
                    if fn:
                        return fn
                    # Sometimes stored one level deeper
                    fn = nc.get("filename", "")
                    if fn:
                        return fn
                except Exception:
                    pass
            return ""

        try:
            query_embedding = LOCAL_EMBED.get_query_embedding(clean_question)
            chroma_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=N_FETCH,
                where=where_clause,
                include=["documents", "metadatas", "distances"]
            )
            docs      = chroma_results.get("documents",  [[]])[0]
            metas     = chroma_results.get("metadatas",  [[]])[0]
            distances = chroma_results.get("distances",  [[]])[0]
        except Exception:
            # Embedding failed → fall back to unranked get()
            fallback = collection.get(
                where=where_clause,
                include=["documents", "metadatas"]
            )
            docs      = fallback.get("documents", [])
            metas     = fallback.get("metadatas", [])
            distances = [0.5] * len(docs)

        if not docs:
            return {
                "response": "No relevant content found. Make sure content is indexed.",
                "history_turns": len(history) // 2
            }

        # ── Step 4: Python-side filename routing for file source ──
        # Three modes:
        # A) Pinned file (request.filename set) → keep only chunks from that file
        # B) Auto-routing (multiple files, no pin) → pick best file by embedding score
        # C) No filter → use all retrieved chunks (single file or cross-file query)
        auto_routed   = False
        best_filename = request.filename  # None unless user pinned a specific file

        if request.source_type == "file":
            if request.filename:
                # A) Pinned: filter results in Python using robust filename extractor
                paired = [(d, m, dist) for d, m, dist in zip(docs, metas, distances)
                          if get_filename_from_meta(m) == request.filename]
                if not paired:
                    # No chunks matched — fall back to using ALL file chunks
                    # (handles edge case where LlamaIndex stored filename differently)
                    pass  # docs/metas/distances remain unfiltered — still useful context
                else:
                    docs, metas, distances = zip(*paired)

            elif not request.category:
                # B) Auto-routing: score each filename by total relevance
                file_registry = load_registry(request.user_id, "files")
                if len(file_registry) > 1:
                    from collections import defaultdict as _dd
                    scores: dict = _dd(float)
                    for meta, dist in zip(metas, distances):
                        fn = get_filename_from_meta(meta)
                        if fn:
                            scores[fn] += max(0.0, 1.0 - float(dist))
                    if scores:
                        best_filename = max(scores, key=lambda k: scores[k])
                        auto_routed   = True
                        # Keep only chunks from the winning file
                        paired = [(d, m) for d, m in zip(docs, metas)
                                  if get_filename_from_meta(m) == best_filename]
                        if paired:
                            docs, metas = zip(*paired)

        # ── Step 4: Build context — top 8 chunks, capped at 6000 chars ──
        N_CHUNKS      = 8
        CHUNK_LIMIT   = 1200
        CONTEXT_LIMIT = 6000

        context_parts = []
        seen_keys     = set()
        total_ctx_len = 0

        for doc, meta in zip(docs[:N_CHUNKS], metas[:N_CHUNKS]):
            if total_ctx_len >= CONTEXT_LIMIT:
                break
            src_info   = meta.get("title") or meta.get("filename") or meta.get("url") or "source"
            chunk_text = doc[:CHUNK_LIMIT]
            dk = chunk_text[:80]
            if dk in seen_keys:
                continue
            seen_keys.add(dk)
            context_parts.append(f"[{src_info}]\n{chunk_text}")
            total_ctx_len += len(chunk_text)

        if not context_parts:
            return {
                "response": "No relevant content found for your question. Please try rephrasing.",
                "history_turns": len(history) // 2
            }

        combined_context = "\n\n---\n\n".join(context_parts)

        source_names     = list(dict.fromkeys(
            meta.get("title") or meta.get("filename") or meta.get("url") or "untitled"
            for meta in metas
        ))
        source_names_str = ", ".join(source_names[:3])

        routing_note = (
            f"\n\n*(Auto-selected: **{best_filename}** as most relevant document)*"
            if auto_routed else ""
        )

        # ── Step 5: Conversation history (last 4 turns) ──
        context_turns = history[-4:] if len(history) >= 4 else history
        history_block = ""
        if context_turns:
            history_block = (
                "Previous conversation:\n"
                + "\n".join(f"{t['role'].upper()}: {t['content']}" for t in context_turns)
                + "\n\n"
            )

        # ── Step 6: Source-type-aware prompt ──
        if request.source_type == "youtube":
            source_intro = (
                f"You have been provided with the transcript of a YouTube video "
                f"({source_names_str}). "
                f"Read the transcript below and answer the question based on it."
            )
        elif request.source_type == "weblink":
            source_intro = (
                f"You have been provided with the text content scraped from a web page "
                f"({source_names_str}). "
                f"Read the content below and answer the question based on it."
            )
        else:
            source_intro = (
                f"You have been provided with text from the document: {source_names_str}. "
                f"Read the content below and answer the question based on it."
            )

        prompt = (
            f"{history_block}"
            f"{source_intro}\n\n"
            f"Instructions:\n"
            f"- Base your answer primarily on the content provided below.\n"
            f"- Be thorough and informative — summarize fully if asked to explain.\n"
            f"- If a specific detail is not in the content, say so briefly, "
            f"but still summarize what IS present that is relevant.\n"
            f"- Do NOT refuse to answer if related content exists.\n\n"
            f"Content:\n{combined_context}\n\n"
            f"Question: {clean_question}\n\n"
            f"Answer:"
        )

        try:
            response_text = LOCAL_LLM.complete(prompt).text.strip()
        except Exception as llm_err:
            response_text = (
                f"LLM error: {str(llm_err)}. "
                "The Ollama model may be busy or overloaded — please retry."
            )

        if not response_text:
            response_text = "I could not generate an answer. Please retry."

        response_text += routing_note

    except Exception as e:
        response_text = f"Search failed: {str(e)}. Make sure content has been indexed."

    history.append({"role": "user",      "content": request.message})
    history.append({"role": "assistant", "content": response_text})
    save_memory(source_memory_key, history)
    return {"response": response_text, "history_turns": len(history) // 2}

@app.get("/memory/{user_id}")
def get_memory(user_id: str, current_user: dict = Depends(get_current_user)):
    """Get main (doc) RAG conversation memory for a user."""
    if current_user["sub"] != user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    history = load_memory(user_id)
    return {"user_id": user_id, "total_turns": len(history) // 2, "history": history}

@app.get("/memory/source/{user_id}/{source_type}")
def get_source_memory(user_id: str, source_type: str, current_user: dict = Depends(get_current_user)):
    """Get source-specific RAG memory (weblink / youtube / file)."""
    if current_user["sub"] != user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    if source_type not in ("weblink", "youtube", "file"):
        raise HTTPException(status_code=400, detail="source_type must be 'weblink', 'youtube', or 'file'.")
    key     = f"{user_id}_{source_type}"
    history = load_memory(key)
    return {"user_id": user_id, "source_type": source_type, "total_turns": len(history) // 2, "history": history}

@app.delete("/memory/{user_id}")
def clear_memory(user_id: str, current_user: dict = Depends(get_current_user)):
    """Clear main RAG memory for a user."""
    if current_user["sub"] != user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    path = f"memory/user_{user_id}.json"
    if os.path.exists(path):
        os.remove(path)
    return {"status": f"Memory cleared for user '{user_id}'."}

@app.delete("/memory/source/{user_id}/{source_type}")
def clear_source_memory(user_id: str, source_type: str, current_user: dict = Depends(get_current_user)):
    """Clear source-specific RAG memory (weblink / youtube / file)."""
    if current_user["sub"] != user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    if source_type not in ("weblink", "youtube", "file"):
        raise HTTPException(status_code=400, detail="source_type must be 'weblink', 'youtube', or 'file'.")
    path = f"memory/user_{user_id}_{source_type}.json"
    if os.path.exists(path):
        os.remove(path)
    return {"status": f"{source_type} memory cleared for user '{user_id}'."}

# =====================================================
# TOOL-CALLING AGENT
# =====================================================

class AgentRequest(BaseModel):
    user_id: str
    question: str
    category: str | None = None

@app.post("/agent")
def agent(request: AgentRequest, current_user: dict = Depends(get_current_user)):
    if current_user["sub"] != request.user_id and current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")
    schema = get_schema()
    routing_prompt = f"""
You are a routing agent for an enterprise AI system.
You have two data sources:
1. SQL — structured SQLite database with schema: {schema}
2. RAG — indexed content from uploaded documents, web pages, and YouTube transcripts
Reply with ONLY one word: SQL, RAG, or BOTH.
Question: {request.question}
"""
    route = LOCAL_LLM.complete(routing_prompt).text.strip().upper()
    if "BOTH" in route:
        route = "BOTH"
    elif "SQL" in route:
        route = "SQL"
    else:
        route = "RAG"
    results = {"route": route, "generated_sql": None, "sql_result": None, "rag_result": None}
    if route in ("SQL", "BOTH"):
        sql_prompt = f"""
You are a SQLite SQL generator.
Database Schema: {schema}
Return ONLY a valid SQLite SELECT query. No explanation.
Question: {request.question}
"""
        sql = LOCAL_LLM.complete(sql_prompt).text.strip()
        sql = sql.replace("```sql", "").replace("```", "").strip()
        results["generated_sql"] = sql
        results["sql_result"]    = run_sql_query(sql)
    if route in ("RAG", "BOTH"):
        index = get_user_index(request.user_id)
        if request.category:
            filters = MetadataFilters(filters=[MetadataFilter(key="category", value=request.category, operator=FilterOperator.EQ)])
            query_engine = index.as_query_engine(llm=LOCAL_LLM, similarity_top_k=5, filters=filters)
        else:
            query_engine = index.as_query_engine(llm=LOCAL_LLM, similarity_top_k=5)
        results["rag_result"] = str(query_engine.query(request.question))
    if route == "BOTH" and results["sql_result"] and results["rag_result"]:
        synthesis = f"""
You are an enterprise AI assistant.
SQL result: {results["sql_result"]}
Document/web/video context: {results["rag_result"]}
Synthesise a concise combined answer to: {request.question}
"""
        results["combined_answer"] = LOCAL_LLM.complete(synthesis).text.strip()
    return results

# =====================================================
# =====================================================
# IMAGE RAG — OpenCV + pytesseract table extraction
# Works 100% offline — NO vision LLM required.
# Optionally enhanced by llava/moondream if available.
#
# Install:
#   pip install pillow pytesseract opencv-python-headless numpy openpyxl
#   apt install tesseract-ocr            # Linux
#   brew install tesseract               # macOS
#   choco install tesseract              # Windows
# =====================================================

def _ocr_extract_table_rows(raw_bytes: bytes) -> list[list[str]]:
    """
    Production OCR pipeline using OpenCV grid-line detection.

    Algorithm:
      1. Load image → greyscale
      2. Threshold to isolate dark lines
      3. Morphological open to extract H-lines and V-lines separately
      4. Detect table regions (areas with many H-lines) and auto-crop
      5. Find cell rectangles from combined H+V line mask
      6. Split side-by-side tables using vertical-gap detection
      7. Group cells into rows by y-centre proximity
      8. OCR each cell individually with pytesseract (PSM 7)
      9. Post-process: remove artefacts, fix merged words

    Returns list of [sub_table_name, ...rows] blocks so the caller can
    write each sub-table to its own Excel sheet.
    Returns [] if opencv/pytesseract are not installed.
    """
    try:
        import cv2
        import numpy as np
        import pytesseract
        from collections import defaultdict

        # ── Load ──
        nparr = np.frombuffer(raw_bytes, np.uint8)
        img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return []
        H, W = img.shape[:2]

        # ── Upscale small images ──
        scale = max(1.0, 1600 / max(H, W))
        if scale > 1.1:
            img = cv2.resize(img, (int(W * scale), int(H * scale)),
                             interpolation=cv2.INTER_CUBIC)
            H, W = img.shape[:2]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        # ── Detect horizontal / vertical lines ──
        min_h_len = max(W // 12, 30)
        min_v_len = max(H // 20, 12)
        h_kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (min_h_len, 1))
        v_kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len))
        h_lines   = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)
        v_lines   = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)
        combined  = cv2.add(h_lines, v_lines)

        # ── Auto-locate table regions (rows with many H-lines) ──
        dil_kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (min_h_len, 60))
        h_dilated   = cv2.dilate(h_lines, dil_kernel)
        reg_conts, _ = cv2.findContours(h_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        table_regions = []
        for c in reg_conts:
            rx, ry, rw, rh = cv2.boundingRect(c)
            if rw > W * 0.12 and rh > 20:
                pad = 8
                table_regions.append((
                    max(0, rx - pad), max(0, ry - pad),
                    min(W, rx + rw + pad), min(H, ry + rh + pad)
                ))

        # If no region found, treat whole image as one region
        if not table_regions:
            table_regions = [(0, 0, W, H)]

        # ── Helper: ONE image_to_data call per region (fast batch OCR) ──
        # Replaces the old per-cell pytesseract.image_to_string approach.
        # A single image_to_data() spawns tesseract ONCE → 5–10× faster.
        # Returns list of (x, y, h, word) tuples with confidence > 25.
        def ocr_region_words(gray_img):
            tsv = pytesseract.image_to_data(
                gray_img, config="--psm 6 --oem 3",
                output_type=pytesseract.Output.DICT
            )
            words = []
            for i in range(len(tsv["text"])):
                word = str(tsv["text"][i]).strip()
                conf = int(tsv["conf"][i])
                if word and conf > 25:
                    wx = int(tsv["left"][i])
                    wy = int(tsv["top"][i])
                    wh = max(int(tsv["height"][i]), 1)
                    word = re.sub(r"[|_\\]", "", word).replace("—", "")
                    word = re.sub(r"([a-zA-Z])([0-9])", r"\1 \2", word)
                    word = re.sub(r"([0-9])([a-zA-Z])", r"\1 \2", word)
                    word = word.strip()
                    if word:
                        words.append((wx, wy, wh, word))
            return words

        # ── Helper: cluster word tokens into table rows + columns ──
        def words_to_rows(words):
            if not words:
                return []
            heights = [h for _, _, h, _ in words]
            row_tol = max(int(np.median(heights) * 0.65), 6)

            # Cluster by y-centre into row buckets
            row_buckets: dict = {}
            for wx, wy, wh, txt in words:
                y_mid = wy + wh // 2
                matched = None
                for ry in row_buckets:
                    if abs(y_mid - ry) <= row_tol:
                        matched = ry
                        break
                if matched is None:
                    matched = y_mid
                    row_buckets[matched] = []
                row_buckets[matched].append((wx, txt))

            # Sort rows top-to-bottom
            sorted_rows = [sorted(row_buckets[k], key=lambda w: w[0])
                           for k in sorted(row_buckets)]

            # Detect column anchors from x-positions
            all_x = sorted(set(wx for wx, _, _, _ in words))
            if len(all_x) > 1:
                diffs   = [all_x[i+1] - all_x[i] for i in range(len(all_x)-1)]
                col_gap = max(int(np.median(diffs) * 2.5), 15)
            else:
                col_gap = 40

            col_anchors: list = []
            for x in all_x:
                if not col_anchors or x - col_anchors[-1] > col_gap:
                    col_anchors.append(x)
            n_cols = max(len(col_anchors), 1)

            def snap(x_val):
                return min(range(n_cols), key=lambda i: abs(col_anchors[i] - x_val))

            result = []
            for word_row in sorted_rows:
                cells = [""] * n_cols
                for wx, wtxt in word_row:
                    ci = snap(wx)
                    cells[ci] = (cells[ci] + " " + wtxt).strip()
                if any(c.strip() for c in cells):
                    result.append(cells)
            return result

        # ── Helper: group grid-cells into rows using word batch OCR ──
        def cells_to_rows(cell_list, gray_img, row_tol=14):
            """
            For grid-detected cells: batch-OCR the entire region once,
            then assign each word to its containing cell bounding box.
            Much faster than calling tesseract once per cell.
            """
            if not cell_list:
                return []
            # Get all words from the region in one shot
            words = ocr_region_words(gray_img)
            if not words:
                return []

            # Assign each word to the cell whose bounding box contains it
            # Cell format: (x, y, w, h)
            row_buckets: dict = defaultdict(lambda: defaultdict(list))
            # Build row/col mapping for cells
            rows_d = defaultdict(list)
            for x, y, w, h in cell_list:
                y_c = y + h // 2
                matched = None
                for ry in rows_d:
                    if abs(y_c - ry) <= row_tol:
                        matched = ry
                        break
                if matched is None:
                    matched = y_c
                rows_d[matched].append((x, y, w, h))

            result_rows = []
            for ry in sorted(rows_d):
                row_cells = sorted(rows_d[ry], key=lambda c: c[0])
                texts = []
                for cx, cy, cw, ch in row_cells:
                    # Collect words whose centre falls inside this cell
                    cell_words = []
                    for wx, wy, wh, wtxt in words:
                        wx_c = wx
                        wy_c = wy + wh // 2
                        pad = 4
                        if (cx - pad <= wx_c <= cx + cw + pad
                                and cy - pad <= wy_c <= cy + ch + pad):
                            cell_words.append((wx, wtxt))
                    cell_text = " ".join(w for _, w in sorted(cell_words)).strip()
                    texts.append(cell_text)
                if any(t.strip() for t in texts):
                    result_rows.append(texts)
            return result_rows

        # ── Helper: split side-by-side tables by x-occupancy gap ──
        def split_by_xgap(cell_list, region_width, min_gap=20):
            """
            Build a pixel-occupancy array from cell x-ranges and find
            runs of unoccupied pixels >= min_gap that lie in the inner
            80 % of the region (avoids margins).  Splits on the largest
            such inner gap.
            """
            if not cell_list:
                return [cell_list]
            occ = np.zeros(region_width, dtype=np.int32)
            for x, y, w, h in cell_list:
                occ[x: x + w] = 1
            zeros = np.where(occ == 0)[0]
            if len(zeros) < 2:
                return [cell_list]
            # Find contiguous runs of zeros
            runs = []
            run_start = zeros[0]
            for i in range(1, len(zeros)):
                if zeros[i] - zeros[i - 1] > 1:
                    runs.append((run_start, zeros[i - 1]))
                    run_start = zeros[i]
            runs.append((run_start, zeros[-1]))
            # Keep only inner gaps (ignore left/right margins)
            margin = region_width * 0.08
            inner = [(s, e, e - s) for s, e in runs
                     if e - s >= min_gap and s > margin and e < region_width - margin]
            if not inner:
                return [cell_list]
            best_s, best_e, _ = max(inner, key=lambda g: g[2])
            split_x = (best_s + best_e) // 2
            left  = [(x, y, w, h) for x, y, w, h in cell_list if x + w // 2 < split_x]
            right = [(x, y, w, h) for x, y, w, h in cell_list if x + w // 2 >= split_x]
            return [s for s in [left, right] if s]

        # ── Helper: remove duplicate header rows ──
        def dedup_header(rows):
            if len(rows) < 2:
                return rows
            def norm(r):
                return [c.lower().replace(" ", "")[:8] for c in r]
            r0 = norm(rows[0])
            r1 = norm(rows[1])
            overlap = sum(1 for a, b in zip(r0, r1)
                          if a and b and (a in b or b in a))
            if overlap >= max(len(r0), 1) * 0.5:
                return [rows[0]] + rows[2:]
            return rows

        # ── Process each detected table region ──
        all_sub_tables = []  # list of list-of-rows

        for rx1, ry1, rx2, ry2 in table_regions:
            region_bgr  = img[ry1:ry2, rx1:rx2]
            region_gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)

            # Re-run line detection on region
            _, r_thresh  = cv2.threshold(region_gray, 200, 255, cv2.THRESH_BINARY_INV)
            rH, rW       = region_bgr.shape[:2]
            rh_kern      = cv2.getStructuringElement(cv2.MORPH_RECT, (max(rW // 12, 30), 1))
            rv_kern      = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(rH // 20, 10)))
            rh_lines     = cv2.morphologyEx(r_thresh, cv2.MORPH_OPEN, rh_kern)
            rv_lines     = cv2.morphologyEx(r_thresh, cv2.MORPH_OPEN, rv_kern)
            r_combined   = cv2.add(rh_lines, rv_lines)

            conts, _ = cv2.findContours(r_combined, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            cells = [
                (x, y, w, h) for c in conts
                for x, y, w, h in [cv2.boundingRect(c)]
                if 14 < w < rW * 0.55 and 8 < h < 90
            ]

            # ── If grid-line detection found enough cells, use it ──
            if len(cells) >= 4:
                sub_tables = split_by_xgap(cells, rW)
                for sub_cells in sub_tables:
                    rows = cells_to_rows(sub_cells, region_gray)
                    rows = dedup_header(rows)
                    if rows:
                        all_sub_tables.append(rows)
            else:
                # ── FALLBACK: word-position clustering (borderless/thin-line tables) ──
                # Uses the same fast batch-OCR helper — one tesseract call
                words = ocr_region_words(region_gray)
                if words:
                    fallback_rows = words_to_rows(words)
                    if fallback_rows:
                        all_sub_tables.append(fallback_rows)

        return all_sub_tables   # list of list-of-rows

    except ImportError:
        return []
    except Exception:
        return []


def _ollama_has_vision_model() -> bool:
    """
    Quick check (≤ 2 s) whether Ollama is running AND has at least one
    vision-capable model (llava / moondream / bakllava).
    Returns False immediately if Ollama is not reachable.
    """
    try:
        r = http_requests.get(
            "http://127.0.0.1:11434/api/tags",
            timeout=(1.5, 1.5)          # (connect_timeout, read_timeout)
        )
        if r.status_code != 200:
            return False
        models = [m.get("name", "") for m in r.json().get("models", [])]
        return any(v in m for v in ("llava", "moondream", "bakllava") for m in models)
    except Exception:
        return False


def _llm_vision_extract(b64_img: str) -> str:
    """
    Attempt Ollama vision model extraction (llava / moondream / bakllava).
    Skips immediately if Ollama is not running or has no vision model.
    Returns raw response text, or empty string if unavailable.
    """
    # ── Fast gate: don't even try if Ollama is unavailable ──
    if not _ollama_has_vision_model():
        return ""

    vision_prompt = (
        "You are an expert document analyst. Carefully analyse this image.\n\n"
        "Step 1 — Write a SUMMARY (3-5 sentences) describing what this image shows.\n\n"
        "Step 2 — Extract ALL tables visible in the image. "
        "For EACH table use this exact format:\n"
        "TABLE_START\n"
        "Column1|Column2|Column3\n"
        "Value1|Value2|Value3\n"
        "TABLE_END\n\n"
        "Rules:\n"
        "- Use | as the column separator\n"
        "- First row is the header\n"
        "- Capture every row and column exactly\n"
        "- If there are NO tables, write: NO_TABLES_FOUND\n"
    )
    for model_name in ["llava", "moondream", "bakllava"]:
        try:
            resp = http_requests.post(
                "http://127.0.0.1:11434/api/generate",
                json={"model": model_name, "prompt": vision_prompt,
                      "images": [b64_img], "stream": False},
                timeout=(5, 90),         # (connect, read) — fast connect fail
            )
            if resp.status_code == 200:
                text = resp.json().get("response", "").strip()
                if text:
                    return text
        except Exception:
            continue
    return ""


@app.post("/image/analyse")
async def analyse_images(
    user_id: str = Form(...),
    token:   str = Form(...),
    files:   list[UploadFile] = File(...),
):
    """
    Dual-path image table extraction — fully non-blocking.

    PATH A — OpenCV grid-line detection + pytesseract OCR (offline, default):
      Runs in a thread-pool executor so the FastAPI event loop stays free
      to handle other requests (login, RAG chat, etc.) while heavy OCR runs.

    PATH B — Ollama vision model (llava/moondream) if installed:
      Only attempted after a fast ≤1.5 s availability check.  Skipped
      entirely when Ollama is not running, so no timeouts occur.
    """
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    payload = decode_token(token)
    if payload["sub"] != user_id and payload.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")

    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment

    wb          = openpyxl.Workbook()
    wb.remove(wb.active)
    summaries   = []
    sheet_index = 1

    # ── ONE availability check for ALL images (not per-image) ──
    vision_available = await asyncio.get_event_loop().run_in_executor(
        None, _ollama_has_vision_model
    )

    for upload in files:
        raw   = await upload.read()
        fname = upload.filename

        # ── PATH A: OCR — run blocking work in thread pool ──
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            ocr_sub_tables = await loop.run_in_executor(pool, _ocr_extract_table_rows, raw)
        method_used = "OCR (OpenCV + pytesseract)" if ocr_sub_tables else "none"

        # ── PATH B: LLM vision — only if Ollama has a vision model ──
        llm_sub_tables = []
        if vision_available:
            b64_img  = base64.b64encode(raw).decode()
            llm_text = await loop.run_in_executor(None, _llm_vision_extract, b64_img)
            if llm_text:
                table_blocks = re.findall(r"TABLE_START\n(.*?)TABLE_END", llm_text, re.DOTALL)
                for blk in table_blocks:
                    rows = []
                    for line in blk.strip().splitlines():
                        line = line.strip()
                        if line:
                            rows.append([c.strip() for c in line.split("|")])
                    if rows:
                        llm_sub_tables.append(rows)
                if llm_sub_tables:
                    method_used = "Vision LLM (llava)"
        else:
            llm_text = ""

        # Choose: prefer LLM if available, else OCR
        final_sub_tables = llm_sub_tables if llm_sub_tables else ocr_sub_tables

        # ── Build summary ──
        if llm_text and not re.search(r"TABLE_START", llm_text):
            img_summary = llm_text
        elif final_sub_tables:
            total_rows = sum(max(len(t) - 1, 0) for t in final_sub_tables)
            cols       = max((len(t[0]) for t in final_sub_tables if t), default=0)
            hdrs       = " | ".join(final_sub_tables[0][0]) if final_sub_tables and final_sub_tables[0] else "—"
            img_summary = (
                f"Detected {len(final_sub_tables)} table(s), "
                f"{total_rows} data row(s), {cols} column(s). "
                f"Columns: {hdrs}"
            )
        else:
            img_summary = (
                "Could not extract table data from this image. "
                "Ensure the image is clear and contains visible grid lines. "
                "Run: sudo apt install tesseract-ocr"
            )

        summaries.append({
            "filename":   fname,
            "summary":    img_summary,
            "method":     method_used,
            "sub_tables": len(final_sub_tables),
        })

        # ── Write each sub-table to its own Excel sheet ──
        if final_sub_tables:
            for t_idx, rows in enumerate(final_sub_tables):
                base       = re.sub(r"[^A-Za-z0-9]", "", fname.rsplit(".", 1)[0])[:12]
                sheet_name = (f"{base}_T{t_idx + 1}" if len(final_sub_tables) > 1 else base)[:31] \
                             or f"Sheet{sheet_index}"

                ws = wb.create_sheet(title=sheet_name)
                sheet_index += 1

                ws.append([f"Source: {fname}  |  Table {t_idx + 1}/{len(final_sub_tables)}  |  {method_used}"])
                title_cell = ws.cell(row=1, column=1)
                title_cell.font = Font(bold=True, size=11, color="FFFFFF")
                title_cell.fill = PatternFill("solid", fgColor="1F4E79")
                n_cols_merge = max(len(rows[0]) if rows else 1, 1)
                ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols_merge)
                ws.append([])

                header_fill = PatternFill("solid", fgColor="2E75B6")
                alt_fill    = PatternFill("solid", fgColor="D6E4F0")

                for r_idx, row in enumerate(rows):
                    ws.append(row)
                    excel_row = r_idx + 3
                    for c_idx in range(1, len(row) + 1):
                        cell = ws.cell(row=excel_row, column=c_idx)
                        cell.alignment = Alignment(wrap_text=False, vertical="center")
                        if r_idx == 0:
                            cell.font = Font(bold=True, color="FFFFFF")
                            cell.fill = header_fill
                        elif r_idx % 2 == 0:
                            cell.fill = alt_fill

                for col in ws.columns:
                    max_len = max((len(str(c.value or "")) for c in col), default=8)
                    ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 50)
        else:
            ws = wb.create_sheet(title=f"Img{sheet_index}"[:31])
            sheet_index += 1
            ws.append([f"Source: {fname}"])
            ws["A1"].font = Font(bold=True, color="FFFFFF")
            ws["A1"].fill = PatternFill("solid", fgColor="C62828")
            ws.append([])
            ws.append(["Note"])
            ws["A3"].font = Font(bold=True)
            ws.append([img_summary])
            ws.column_dimensions["A"].width = 90

    # ── Serialise workbook ──
    excel_buf = io.BytesIO()
    wb.save(excel_buf)
    excel_buf.seek(0)
    excel_b64 = base64.b64encode(excel_buf.read()).decode()

    summary_lines = []
    for s in summaries:
        tag = f"[{s['method']}]" if s["method"] != "none" else "[extraction failed]"
        summary_lines.append(
            f"📄 **{s['filename']}** {tag}\n"
            f"{s['sub_tables']} table(s) extracted\n"
            f"{s['summary']}"
        )

    return {
        "summary":     "\n\n---\n\n".join(summary_lines),
        "excel_b64":   excel_b64,
        "file_count":  len(files),
        "sheet_count": sheet_index - 1,
    }

# =====================================================
# SYSTEM MONITORING
# =====================================================

@app.get("/health")
def health_check():
    uptime_seconds = (datetime.now() - APP_START_TIME).total_seconds()
    uptime_str = f"{int(uptime_seconds//3600)}h {int((uptime_seconds%3600)//60)}m {int(uptime_seconds%60)}s"
    cpu_percent = psutil.cpu_percent(interval=0.5)
    mem  = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    try:
        collections        = chroma_client.list_collections()
        chroma_collections = len(collections)
        chroma_total_docs  = sum(chroma_client.get_collection(c.name).count() for c in collections)
        chroma_status      = "ok"
    except Exception as e:
        chroma_collections = 0; chroma_total_docs = 0; chroma_status = f"error: {str(e)}"
    try:
        conn = sqlite3.connect("enterprise.db")
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM sales")
        sql_row_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM users")
        user_count = cursor.fetchone()[0]
        conn.close()
        sqlite_status = "ok"
    except Exception as e:
        sql_row_count = 0; user_count = 0; sqlite_status = f"error: {str(e)}"
    try:
        import httpx
        llm_resp   = httpx.get("http://127.0.0.1:11434/api/tags", timeout=3)
        llm_status = "ok" if llm_resp.status_code == 200 else "unreachable"
    except Exception:
        llm_status = "unreachable"
    os.makedirs("memory", exist_ok=True)
    return {
        "status": "ok",
        "uptime": uptime_str,
        "uptime_seconds": round(uptime_seconds, 1),
        "system": {
            "cpu_percent":     cpu_percent,
            "memory_used_gb":  round(mem.used  / (1024**3), 2),
            "memory_total_gb": round(mem.total / (1024**3), 2),
            "memory_percent":  mem.percent,
            "disk_used_gb":    round(disk.used  / (1024**3), 2),
            "disk_total_gb":   round(disk.total / (1024**3), 2),
            "disk_percent":    disk.percent,
        },
        "services": {"llm": llm_status, "chromadb": chroma_status, "sqlite": sqlite_status},
        "data": {
            "chroma_collections":     chroma_collections,
            "chroma_total_documents": chroma_total_docs,
            "sqlite_sales_rows":      sql_row_count,
            "registered_users":       user_count,
        },
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
