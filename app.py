python
import os, glob, re, json, hashlib
from typing import List, Tuple, Dict, Any
from fastapi import FastAPI, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from pypdf import PdfReader
from dotenv import load_dotenv

# ==== OpenAI SDK ====
# pip install openai>=1.0.0
from openai import OpenAI

load_dotenv()

# ====== 設定 ======
DOC_DIR = os.environ.get("RAG_DOC_DIR", "./docs")
INDEX_PATH = os.environ.get("RAG_INDEX_PATH", "./index.json")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL  = os.environ.get("RAG_CHAT_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "100"))
TOP_K = int(os.environ.get("RAG_TOP_K", "4"))
MAX_CONTEXT_CHARS = int(os.environ.get("RAG_MAX_CONTEXT_CHARS", "6000"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("環境変数 OPENAI_API_KEY が設定されていません。.env を参照してください。")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(title="Ultra Simple RAG (OpenAI-only cost)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("RAG_CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ====== ユーティリティ ======
def read_text(path:str) -> str:
    if path.lower().endswith(".pdf"):
        out = []
        with open(path, "rb") as f:
            pdf = PdfReader(f)
            for p in pdf.pages:
                try:
                    out.append(p.extract_text() or "")
                except Exception:
                    out.append("")
        return "\n".join(out)
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

def clean_text(s:str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s

def chunk_text(s:str, size:int, overlap:int) -> List[str]:
    if not s:
        return []
    chunks = []
    start = 0
    n = len(s)
    while start < n:
        end = min(start + size, n)
        chunks.append(s[start:end])
        if end == n:
            break
        start = end - overlap if end - overlap > start else end
    return chunks

def file_hash(path:str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(8192)
            if not b: break
            h.update(b)
    return h.hexdigest()

def embed_batch(texts:List[str]) -> List[List[float]]:
    # OpenAI Embeddings
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]

def cosine_sim(a:np.ndarray, b:np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0: return 0.0
    return float(np.dot(a, b) / denom)

# ====== インデックス ======
def build_index() -> Dict[str, Any]:
    index: Dict[str, Any] = {"items": [], "meta": {"embed_model": EMBED_MODEL, "doc_dir": DOC_DIR}}
    paths = []
    for ext in ("*.md","*.txt","*.pdf"):
        paths += glob.glob(os.path.join(DOC_DIR, ext))
    if not paths:
        # 空でも index.json を作る
        with open(INDEX_PATH, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False)
        return index

    # 事前にすべて読み出し・分割
    items = []
    for p in paths:
        raw = clean_text(read_text(p))
        if not raw: 
            continue
        chunks = chunk_text(raw, CHUNK_SIZE, CHUNK_OVERLAP)
        title = os.path.basename(p)
        # 軽い見出し補強
        chunks = [f"{title}\n{c}" for c in chunks]
        for i, ch in enumerate(chunks):
            items.append({"source": title, "chunk": ch, "fid": f"{file_hash(p)[:10]}-{i}"})
    # 埋め込みはバッチで
    batch = [it["chunk"] for it in items]
    embs = embed_batch(batch) if batch else []
    for it, e in zip(items, embs):
        it["embedding"] = e

    index["items"] = items
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    return index

def load_or_build_index() -> Dict[str, Any]:
    if os.path.exists(INDEX_PATH):
        try:
            with open(INDEX_PATH, "r", encoding="utf-8") as f:
                idx = json.load(f)
            # docs が更新されている可能性 → 毎回再構築でも簡潔
            return build_index()
        except Exception:
            return build_index()
    else:
        return build_index()

INDEX = load_or_build_index()

# ====== RAG ======
class AskPayload(BaseModel):
    question: str

def retrieve(q:str, k:int=TOP_K) -> List[Tuple[str,str]]:
    # "query: " 前置は e5 用だが、OpenAI埋め込みでも素のままで良好。必要に応じて整形。
    q_vec = np.array(embed_batch([q])[0], dtype=np.float32)
    scored = []
    for it in INDEX["items"]:
        vec = np.array(it["embedding"], dtype=np.float32)
        score = cosine_sim(q_vec, vec)
        scored.append((score, it))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    total_chars = 0
    for score, it in scored[: max(k*2, k)]:  # 少し広めに拾ってから長さで切る
        if total_chars > MAX_CONTEXT_CHARS: break
        out.append((it["chunk"], it["source"]))
        total_chars += len(it["chunk"])
        if len(out) >= k and total_chars >= MAX_CONTEXT_CHARS:
            break
    return out

def build_prompt(question:str, contexts:List[Tuple[str,str]]) -> List[Dict[str, str]]:
    ctx = "\n\n---\n\n".join([f"[出典: {src}]\n{txt}" for txt, src in contexts])
    sys = (
        "あなたは厳密で簡潔な日本語アシスタントです。"
        "与えられたコンテキストのみを根拠に回答してください。"
        "根拠が不十分な場合は「不明」と答えてください。"
        "出典ファイル名も簡潔に示してください。"
    )
    user = f"# コンテキスト\n{ctx}\n\n# 質問\n{question}\n\n# 指示\n- 要点→根拠の順で簡潔に。"
    return [
        {"role":"system","content":sys},
        {"role":"user","content":user},
    ]

def generate(messages:List[Dict[str,str]]) -> str:
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

# ====== API ======
@app.post("/ask")
def ask(payload: AskPayload):
    q = (payload.question or "").strip()
    if not q:
        return {"answer":"質問を入れてください。", "sources":[]}
    ctxs = retrieve(q, TOP_K)
    msgs = build_prompt(q, ctxs)
    ans = generate(msgs)
    return {"answer": ans, "sources": [s for _, s in ctxs]}
