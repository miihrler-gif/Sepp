"""
Lokaler RAG-Prototyp + kontrollierter CLI-Endpunkt:
Verzeichnis indexieren -> relevante Ausschnitte suchen -> LLM fragen / CLI ausführen.

Start:  python app.py   (öffnet http://127.0.0.1:8000)
Benötigt: pip install fastapi uvicorn numpy sentence-transformers openai pydantic
"""
import json
import logging
import os
import pickle
import re
import sys
import threading
import webbrowser
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rag.chat")

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from cli_runner import run_command  # noqa: E402

DATA = BASE / "data"
DATA.mkdir(exist_ok=True)
CONFIG_FILE = DATA / "config.json"
INDEX_FILE = DATA / "index.pkl"

ALLOWED_CLI_EXECUTABLES = {"python", "python.exe", "pytest", "git"}

DEFAULT_CONFIG = {
    "directory": "",
    "base_url": "https://api.groq.com/openai/v1",
    "api_key": "",  # Besser per Umgebungsvariable GROQ_API_KEY, OPENAI_API_KEY oder im UI setzen
    "model": "openai/gpt-oss-120b",
    "embedding_model": "intfloat/multilingual-e5-small",
    "chunk_size": 900,
    "chunk_overlap": 150,
    "top_k": 6,
    "max_tokens": 2000,
    "system_prompt": (
        "Du bist ein hilfreicher Assistent, der Fragen anhand der bereitgestellten "
        "Dokumentauszüge beantwortet. Stütze dich auf diese Auszüge und nenne die Quellen "
        "in eckigen Klammern, z. B. [bericht.pdf]. Steht die Antwort nicht in den Auszügen, "
        "sage das offen und trenne klar zwischen Dokumentwissen und deinem Allgemeinwissen."
    ),
}

TEXT_EXT = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".yaml", ".yml", ".xml",
    ".log", ".ini", ".toml", ".py", ".js", ".ts", ".java", ".c", ".cpp", ".cs", ".sql",
}
SUPPORTED_EXT = TEXT_EXT | {".pdf", ".docx", ".pptx", ".html", ".htm"}


# --------------------------------------------------------------------------- Konfiguration
def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if "claude_model" in saved and "model" not in saved:
                saved["model"] = saved.pop("claude_model")
            cfg.update(saved)
        except Exception:
            pass
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_api_key(cfg: dict) -> str:
    return (
        cfg.get("api_key")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GROQ_API_KEY")
        or ""
    )


# --------------------------------------------------------------------------- Text extrahieren
def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".docx":
        import docx

        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n\n".join(parts)
    if ext == ".pptx":
        from pptx import Presentation

        prs = Presentation(str(path))
        out = []
        for i, slide in enumerate(prs.slides, 1):
            out.append(f"[Folie {i}]")
            for shape in slide.shapes:
                if shape.has_text_frame:
                    out.append(shape.text_frame.text)
                if getattr(shape, "has_table", False) and shape.has_table:
                    for row in shape.table.rows:
                        out.append(" | ".join(c.text for c in row.cells))
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                out.append(slide.notes_slide.notes_text_frame.text)
        return "\n\n".join(out)
    if ext in (".html", ".htm"):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(read_text(path), "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text("\n")
    if ext in TEXT_EXT:
        return read_text(path)
    return ""


# --------------------------------------------------------------------------- Chunking
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("chunk_size muss größer als 0 sein.")
    overlap = max(0, min(overlap, size // 2))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    cur = ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        while len(para) > size:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(para[:size])
            step = max(1, size - overlap)
            para = para[step:]
        if not cur:
            cur = para
        elif len(cur) + len(para) + 2 <= size:
            cur = f"{cur}\n\n{para}"
        else:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = f"{tail}\n\n{para}" if tail else para
    if cur:
        chunks.append(cur)
    return chunks


# --------------------------------------------------------------------------- Embeddings
_model = None
_model_name = None


def embed(texts: list[str], kind: str, model_name: str) -> np.ndarray:
    """kind: 'passage' (Dokumente) oder 'query' (Frage). E5-Modelle brauchen diese Präfixe."""
    global _model, _model_name
    if _model is None or _model_name != model_name:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(model_name)
        _model_name = model_name
    if "e5" in model_name.lower():
        texts = [f"{kind}: {t}" for t in texts]
    vecs = _model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


# --------------------------------------------------------------------------- Index
class Index:
    def __init__(self):
        self.signature = ""
        self.files: dict[str, list] = {}
        self.chunks: list[dict] = []
        self.emb = np.zeros((0, 0), dtype=np.float32)
        self.status = {"running": False, "message": "", "done": 0, "total": 0, "error": None, "warnings": []}
        self.load()

    def reset(self, signature: str):
        self.signature = signature
        self.files, self.chunks = {}, []
        self.emb = np.zeros((0, 0), dtype=np.float32)

    def load(self):
        if INDEX_FILE.exists():
            try:
                d = pickle.loads(INDEX_FILE.read_bytes())
                self.signature, self.files, self.chunks, self.emb = d["signature"], d["files"], d["chunks"], d["emb"]
            except Exception:
                pass

    def save(self):
        data = {"signature": self.signature, "files": self.files, "chunks": self.chunks, "emb": self.emb}
        INDEX_FILE.write_bytes(pickle.dumps(data))


index = Index()
index_lock = threading.Lock()


def run_index(cfg: dict, rebuild: bool):
    st = index.status
    st.update(running=True, message="Suche Dateien …", done=0, total=0, error=None, warnings=[])
    try:
        root = Path(cfg["directory"])
        if not root.is_dir():
            raise ValueError(f"Verzeichnis nicht gefunden: {cfg['directory']}")

        ignored_dirs = {
            ".venv", "venv", "env", ".env",
            "__pycache__", ".git", ".pytest_cache", ".mypy_cache",
            "node_modules", "dist", "build", "data",
        }

        found = {}
        for p in root.rglob("*"):
            rel_parts = p.relative_to(root).parts
            if any(part.lower() in ignored_dirs for part in rel_parts):
                continue
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT and not p.name.startswith("~$"):
                s = p.stat()
                found[str(p)] = [s.st_mtime, s.st_size]

        with index_lock:
            sig = f"{cfg['embedding_model']}|{cfg['chunk_size']}|{cfg['chunk_overlap']}"
            if rebuild or index.signature != sig:
                index.reset(sig)

            changed = [f for f, v in found.items() if index.files.get(f) != v]
            drop = set(changed) | {f for f in index.files if f not in found}
            if drop:
                keep = [i for i, c in enumerate(index.chunks) if c["file"] not in drop]
                index.chunks = [index.chunks[i] for i in keep]
                index.emb = index.emb[keep] if keep else np.zeros((0, 0), dtype=np.float32)
                for f in drop:
                    index.files.pop(f, None)

            st["total"] = len(changed)
            for n, f in enumerate(changed, 1):
                st.update(message=f"Lese {Path(f).name}", done=n - 1)
                try:
                    text = extract_text(Path(f))
                    pieces = chunk_text(text, cfg["chunk_size"], cfg["chunk_overlap"])
                    if pieces:
                        vecs = embed(pieces, "passage", cfg["embedding_model"])
                        index.chunks += [{"file": f, "n": i, "text": t} for i, t in enumerate(pieces)]
                        index.emb = vecs if index.emb.size == 0 else np.vstack([index.emb, vecs])
                    elif Path(f).suffix.lower() == ".pdf":
                        st["warnings"].append(f"{Path(f).name}: kein Text gefunden (evtl. gescannt)")
                except Exception as e:
                    st["warnings"].append(f"{Path(f).name}: {e}")
                index.files[f] = found[f]
            index.save()
        st.update(message=f"Fertig: {len(index.files)} Dateien, {len(index.chunks)} Abschnitte", done=st["total"])
    except Exception as e:
        st["error"] = str(e)
        st["message"] = "Fehler"
    finally:
        st["running"] = False


def search(question: str, cfg: dict) -> list[dict]:
    if not index.chunks:
        return []
    q = embed([question], "query", cfg["embedding_model"])[0]
    scores = index.emb @ q
    top = np.argsort(-scores)[: int(cfg["top_k"])]
    root = cfg["directory"]
    hits = []
    for i in top:
        c = index.chunks[i]
        try:
            rel = str(Path(c["file"]).relative_to(root))
        except ValueError:
            rel = c["file"]
        hits.append({"file": rel, "n": c["n"], "score": round(float(scores[i]), 3), "text": c["text"]})
    return hits


# --------------------------------------------------------------------------- API
app = FastAPI()


class CliRequest(BaseModel):
    command: str | list[str] = Field(..., description="Kommandozeilen-Befehl als String oder Argumentliste")
    workdir: str | None = Field(default=None, description="Relativer Pfad innerhalb des Projektverzeichnisses")
    timeout_sec: int = Field(default=30, ge=1, le=300)


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/config")
def get_config():
    cfg = load_config()
    cfg["api_key_set"] = bool(resolve_api_key(cfg))
    cfg["api_key"] = ""
    return cfg


@app.post("/api/config")
def set_config(new: dict):
    cfg = load_config()
    for key in DEFAULT_CONFIG:
        if key not in new:
            continue
        if key == "api_key" and not new[key]:
            continue
        cfg[key] = new[key]
    for key in ("chunk_size", "chunk_overlap", "top_k", "max_tokens"):
        cfg[key] = int(cfg[key])
    save_config(cfg)
    return {"ok": True}


@app.post("/api/index")
def start_index(body: dict | None = None):
    if index.status["running"]:
        raise HTTPException(409, "Indexierung läuft bereits.")
    cfg = load_config()
    threading.Thread(target=run_index, args=(cfg, bool((body or {}).get("rebuild"))), daemon=True).start()
    return {"ok": True}


@app.get("/api/status")
def status():
    return {**index.status, "files": len(index.files), "chunks": len(index.chunks)}


@app.post("/api/chat")
def chat(body: dict):
    log.info("Eingehender Chat-Request mit Keys: %s | History-Einträge: %d", list(body.keys()), len(body.get("history") or []))
    question = (body.get("question") or "").strip()
    if not question:
        log.warning("400: Leere Frage erhalten.")
        raise HTTPException(400, "Bitte eine Frage eingeben.")

    cfg = load_config()
    api_key = resolve_api_key(cfg)
    masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else ("gesetzt" if api_key else "FEHLT")
    log.info("Konfiguration geladen: model=%s | base_url=%s | api_key=%s", cfg.get("model"), cfg.get("base_url"), masked_key)

    if not api_key:
        log.warning("400: Kein API-Schlüssel gesetzt.")
        raise HTTPException(400, "Kein API-Schlüssel gesetzt (Einstellungen, OPENAI_API_KEY oder GROQ_API_KEY).")

    if not index.chunks:
        log.warning("400: Index ist leer (0 Chunks).")
        raise HTTPException(400, "Der Index ist leer. Bitte zuerst ein Verzeichnis indexieren.")

    hits = search(question, cfg)
    log.info("Suche abgeschlossen: %d Treffer (Top-Score: %s)", len(hits), hits[0]["score"] if hits else "n/a")

    context = "\n\n".join(
        f'<dokument quelle="{h["file"]}" abschnitt="{h["n"]}">\n{h["text"]}\n</dokument>' for h in hits
    )
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in (body.get("history") or [])[-10:]
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    messages = (
        [{"role": "system", "content": cfg["system_prompt"]}]
        + history
        + [{"role": "user", "content": f"<kontext>\n{context}\n</kontext>\n\nFrage: {question}"}]
    )

    from openai import APIError, OpenAI

    try:
        base_url = (cfg.get("base_url") or "").strip() or None
        client = OpenAI(api_key=api_key, base_url=base_url)
        log.info("Sende Anfrage an LLM (model=%s, base_url=%s, messages=%d)...", cfg["model"], base_url or "default", len(messages))
        resp = client.chat.completions.create(
            model=cfg["model"],
            max_tokens=cfg["max_tokens"],
            messages=messages,
        )
    except APIError as e:
        log.error("502: LLM-API-Fehler: %s", e)
        raise HTTPException(502, f"LLM-API-Fehler: {e}")
    except Exception as e:
        log.exception("Unerwarteter Fehler beim LLM-Aufruf: %s", e)
        raise HTTPException(500, f"Interner Fehler: {e}")

    answer = resp.choices[0].message.content or ""
    log.info("Antwort erhalten (%d Zeichen).", len(answer))
    return {"answer": answer, "sources": hits}


@app.post("/api/cli")
def exec_cli(req: CliRequest):
    try:
        result = run_command(
            command=req.command,
            workdir=req.workdir,
            timeout_sec=req.timeout_sec,
            allowed_executables=ALLOWED_CLI_EXECUTABLES,
        )
    except (ValueError, FileNotFoundError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return result.to_dict()


if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)