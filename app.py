"""
Lokaler RAG-Prototyp + kontrollierter CLI-Endpunkt + Builder-Loop mit Port-8001-Verifikation.
Start: python app.py (öffnet http://127.0.0.1:8000)
"""
import difflib
import json
import logging
import os
import pickle
import re
import subprocess
import sys
import threading
import time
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

from agent_loop import (  # noqa: E402
    IGNORED_DIRS,
    MAX_ATTEMPTS,
    REQ_FILE,
    SMOKE_PORT,
    call_builder,
    call_supervisor,
    extract_file_updates,
    http_ok,
    is_port_open,
    list_editable_files,
    load_llm_settings,
    load_requirements,
    resolve_safe_project_file,
    run_app_smoke_test,
    run_cli_checks,
    stop_smoke_server,
    get_git_status,
    run_git_commit,
    run_git_rollback,
)
from cli_runner import run_command  # noqa: E402

DATA = BASE / "data"
DATA.mkdir(exist_ok=True)
CONFIG_FILE = DATA / "config.json"
INDEX_FILE = DATA / "index.pkl"

ALLOWED_CLI_EXECUTABLES = {"python", "python.exe", "pytest", "git"}

DEFAULT_CONFIG = {
    "directory": str(BASE),
    "base_url": "https://api.groq.com/openai/v1",
    "api_key": "",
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


_model = None
_model_name = None


def embed(texts: list[str], kind: str, model_name: str) -> np.ndarray:
    global _model, _model_name
    if _model is None or _model_name != model_name:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(model_name)
        _model_name = model_name
    if "e5" in model_name.lower():
        texts = [f"{kind}: {t}" for t in texts]
    vecs = _model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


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

        found = {}
        for p in root.rglob("*"):
            rel_parts = p.relative_to(root).parts
            if any(part.lower() in IGNORED_DIRS for part in rel_parts):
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


app = FastAPI()


class CliRequest(BaseModel):
    command: str | list[str] = Field(..., description="Kommandozeilen-Befehl als String oder Argumentliste")
    workdir: str | None = Field(default=None, description="Relativer Pfad innerhalb des Projektverzeichnisses")
    timeout_sec: int = Field(default=30, ge=1, le=300)


class AgentRunRequest(BaseModel):
    task: str = Field(..., min_length=2)
    target_dir: str = Field(default=str(BASE))
    hint_files: list[str] = Field(default_factory=lambda: ["app.py"])
    extra_commands: list[str] = Field(default_factory=list)
    keep_smoke_running: bool = Field(default=True)


agent_state: dict = {
    "running": False,
    "task": "",
    "target_dir": str(BASE),
    "attempt": 0,
    "max_attempts": MAX_ATTEMPTS,
    "status": "Bereit",
    "passed": None,
    "history": [],
    "error": None,
    "smoke_port": SMOKE_PORT,
    "smoke_running": False,
    "smoke_url": f"http://127.0.0.1:{SMOKE_PORT}",
    "smoke_logs": "",
}
agent_lock = threading.Lock()
_smoke_proc: subprocess.Popen | None = None
_smoke_timer: threading.Timer | None = None


def _schedule_smoke_autostop(seconds: float = 90.0) -> None:
    global _smoke_timer
    if _smoke_timer is not None:
        _smoke_timer.cancel()

    def _stop_later():
        _stop_live_smoke_server(reason="Automatisch nach Verifikationsfenster gestoppt.")

    _smoke_timer = threading.Timer(seconds, _stop_later)
    _smoke_timer.daemon = True
    _smoke_timer.start()


def _stop_live_smoke_server(reason: str = "Gestoppt.") -> None:
    global _smoke_proc, _smoke_timer
    if _smoke_timer is not None:
        _smoke_timer.cancel()
        _smoke_timer = None
    logs = stop_smoke_server(_smoke_proc)
    _smoke_proc = None
    with agent_lock:
        agent_state["smoke_running"] = False
        if logs:
            agent_state["smoke_logs"] = f"{reason}\n{logs}".strip()
        elif reason:
            agent_state["smoke_logs"] = reason


def _start_or_verify_smoke_server(root: Path, port: int = SMOKE_PORT) -> tuple[bool, str]:
    global _smoke_proc
    _stop_live_smoke_server(reason="")
    ok, log_text, proc = run_app_smoke_test(
        allowed_root=root,
        port=port,
        keep_running=True,
    )
    with agent_lock:
        agent_state["smoke_logs"] = log_text
        agent_state["smoke_running"] = bool(ok and proc is not None and proc.poll() is None)
    if ok and proc is not None:
        _smoke_proc = proc
        _schedule_smoke_autostop(90.0)
    return ok, log_text


def _run_agent_background(
    task: str,
    target_dir: str,
    hint_files: list[str],
    extra_commands: list[str],
    keep_smoke_running: bool,
) -> None:
    try:
        root = Path(target_dir).resolve()
        if not root.is_relative_to(BASE):
            raise ValueError(f"Verzeichnis außerhalb von {BASE} ist nicht erlaubt.")
        if not root.is_dir():
            raise FileNotFoundError(f"Verzeichnis nicht gefunden: {root}")

        api_key, base_url, model = load_llm_settings()
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        requirements = load_requirements()
        project_files = list_editable_files(root)

        initial_contexts: dict[str, str] = {}
        for h in hint_files[:2]:
            try:
                p = resolve_safe_project_file(h, root)
                if p.is_file():
                    initial_contexts[str(p.relative_to(root)).replace("\\", "/")] = p.read_text(
                        encoding="utf-8"
                    )
            except Exception:
                continue

        feedback = ""
        fallback_file = hint_files[0] if hint_files else "app.py"

        for attempt in range(1, MAX_ATTEMPTS + 1):
            with agent_lock:
                agent_state["attempt"] = attempt
                agent_state["status"] = f"Versuch {attempt}/{MAX_ATTEMPTS}: Builder arbeitet …"

            raw_out = call_builder(
                client, model, task, requirements, project_files, initial_contexts, feedback
            )

            try:
                file_updates = extract_file_updates(
                    raw_out, allowed_root=root, fallback_rel_path=fallback_file
                )
            except Exception as exc:
                feedback = f"Patch konnte nicht angewendet werden: {exc}"
                with agent_lock:
                    agent_state["history"].append(
                        {
                            "attempt": attempt,
                            "diff": "",
                            "checks_ok": False,
                            "check_output": feedback,
                            "sup_ok": True,
                            "sup_report": "VERDICT: PASS (Supervisor im Prototyping-Modus deaktiviert)",
                        }
                    )
                continue

            if not file_updates:
                feedback = (
                    "Kein gültiger PATCH- oder FILE-Block erkannt. "
                    "Nutze === PATCH: pfad === mit <<<<<<< SEARCH / ======= / >>>>>>> REPLACE."
                )
                with agent_lock:
                    agent_state["history"].append(
                        {
                            "attempt": attempt,
                            "diff": "",
                            "checks_ok": False,
                            "check_output": feedback,
                            "sup_ok": True,
                            "sup_report": "VERDICT: PASS (Supervisor im Prototyping-Modus deaktiviert)",
                        }
                    )
                continue

            snapshots: dict[Path, str | None] = {}
            diff_parts: list[str] = []
            modified_paths: list[Path] = []

            for rel_path, new_content in file_updates.items():
                target_p = resolve_safe_project_file(rel_path, root)
                old_content = target_p.read_text(encoding="utf-8") if target_p.exists() else None
                snapshots[target_p] = old_content
                target_p.parent.mkdir(parents=True, exist_ok=True)
                target_p.write_text(new_content, encoding="utf-8")
                modified_paths.append(target_p)

                diff_parts.append(
                    "".join(
                        difflib.unified_diff(
                            (old_content or "").splitlines(keepends=True),
                            new_content.splitlines(keepends=True),
                            fromfile=f"a/{rel_path}",
                            tofile=f"b/{rel_path}",
                        )
                    )
                )

            diff_text = "\n".join(diff_parts)

            with agent_lock:
                agent_state["status"] = (
                    f"Versuch {attempt}/{MAX_ATTEMPTS}: Syntax-Check & Smoke-Start auf Port {SMOKE_PORT} …"
                )

            checks_ok, check_output, live_proc = run_cli_checks(
                modified_paths,
                allowed_root=root,
                extra_commands=extra_commands or None,
                run_smoke_start=True,
                keep_smoke_running=keep_smoke_running,
            )

            sup_ok, sup_report = call_supervisor(
                client, model, requirements, diff_text, check_output
            )

            entry = {
                "attempt": attempt,
                "diff": diff_text,
                "checks_ok": checks_ok,
                "check_output": check_output,
                "sup_ok": sup_ok,
                "sup_report": sup_report,
            }
            with agent_lock:
                agent_state["history"].append(entry)

            if checks_ok and sup_ok:
                global _smoke_proc
                if keep_smoke_running and live_proc is not None and live_proc.poll() is None:
                    _smoke_proc = live_proc
                    _schedule_smoke_autostop(90.0)
                    with agent_lock:
                        agent_state["smoke_running"] = True
                        agent_state["smoke_logs"] = check_output
                with agent_lock:
                    agent_state["passed"] = True
                    agent_state["status"] = (
                        f"Erfolg in Versuch {attempt}/{MAX_ATTEMPTS} – App läuft auf Port {SMOKE_PORT} zur Verifikation"
                    )
                return

            if live_proc is not None:
                stop_smoke_server(live_proc)

            for p, old_c in snapshots.items():
                if old_c is None:
                    if p.exists():
                        p.unlink()
                else:
                    p.write_text(old_c, encoding="utf-8")

            feedback = f"CLI/Smoke-Start OK: {checks_ok}\n{check_output}"
            if attempt < MAX_ATTEMPTS:
                time.sleep(2)

        with agent_lock:
            agent_state["passed"] = False
            agent_state["status"] = f"Abbruch nach {MAX_ATTEMPTS} Versuchen (Rollback durchgeführt)"
    except Exception as exc:
        with agent_lock:
            agent_state["error"] = str(exc)
            agent_state["passed"] = False
            agent_state["status"] = "Fehler"
    finally:
        with agent_lock:
            agent_state["running"] = False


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


@app.get("/api/requirements")
def get_requirements():
    return {"content": load_requirements()}


@app.post("/api/requirements")
def save_requirements(body: dict):
    content = body.get("content")
    if not isinstance(content, str):
        raise HTTPException(400, "Ungültiger Inhalt.")
    REQ_FILE.write_text(content, encoding="utf-8")
    return {"ok": True}


@app.get("/api/agent/status")
def get_agent_status():
    global _smoke_proc
    alive = _smoke_proc is not None and _smoke_proc.poll() is None
    if not alive and _smoke_proc is not None:
        _smoke_proc = None
    with agent_lock:
        agent_state["smoke_running"] = bool(
            alive and is_port_open("127.0.0.1", SMOKE_PORT)
        )
        return dict(agent_state)


@app.post("/api/agent/verify")
def verify_smoke_app():
    ok, log_text = _start_or_verify_smoke_server(BASE, SMOKE_PORT)
    reachable = ok and http_ok(f"http://127.0.0.1:{SMOKE_PORT}/api/config")
    return {
        "ok": ok,
        "reachable": reachable,
        "url": f"http://127.0.0.1:{SMOKE_PORT}",
        "logs": log_text,
    }


@app.post("/api/agent/stop-verify")
def stop_verify_smoke_app():
    _stop_live_smoke_server("Verifikations-Instanz auf Port 8001 beendet.")
    return {"ok": True}


@app.post("/api/agent/run")
def start_agent_run(req: AgentRunRequest):
    with agent_lock:
        if agent_state["running"]:
            raise HTTPException(409, "Builder-Loop läuft bereits.")
        agent_state.update(
            {
                "running": True,
                "task": req.task.strip(),
                "target_dir": req.target_dir.strip() or str(BASE),
                "attempt": 0,
                "max_attempts": MAX_ATTEMPTS,
                "status": "Starte …",
                "passed": None,
                "history": [],
                "error": None,
                "smoke_logs": "",
            }
        )
    threading.Thread(
        target=_run_agent_background,
        args=(
            req.task.strip(),
            req.target_dir.strip() or str(BASE),
            req.hint_files,
            req.extra_commands,
            req.keep_smoke_running,
        ),
        daemon=True,
    ).start()
    return {"ok": True}


@app.post("/api/chat")
def chat(body: dict):
    question = (body.get("question") or "").strip()
    if not question:
        raise HTTPException(400, "Bitte eine Frage eingeben.")

    cfg = load_config()
    api_key = resolve_api_key(cfg)
    if not api_key:
        raise HTTPException(400, "Kein API-Schlüssel gesetzt (Einstellungen, OPENAI_API_KEY oder GROQ_API_KEY).")

    if not index.chunks:
        raise HTTPException(400, "Der Index ist leer. Bitte zuerst ein Verzeichnis indexieren.")

    hits = search(question, cfg)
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
        resp = client.chat.completions.create(
            model=cfg["model"],
            max_tokens=cfg["max_tokens"],
            messages=messages,
        )
    except APIError as e:
        raise HTTPException(502, f"LLM-API-Fehler: {e}")
    except Exception as e:
        raise HTTPException(500, f"Interner Fehler: {e}")

    return {"answer": resp.choices[0].message.content or "", "sources": hits}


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

class GitCommitRequest(BaseModel):
    message: str = Field(default="", description="Commit-Nachricht für die Iteration")


@app.get("/api/agent/git-status")
def api_agent_git_status():
    ok, output = get_git_status(BASE)
    return {"ok": ok, "status": output}


@app.post("/api/agent/git-commit")
def api_agent_git_commit(req: GitCommitRequest):
    with agent_lock:
        if agent_state["running"]:
            raise HTTPException(409, "Builder-Loop läuft gerade – bitte warten.")
        default_msg = f"feat(agent): {agent_state.get('task') or 'Iteration'}"
    msg = (req.message or "").strip() or default_msg
    ok, output = run_git_commit(msg, BASE)
    with agent_lock:
        agent_state["git_last_action"] = output
    if not ok:
        raise HTTPException(400, output)
    return {"ok": True, "message": msg, "output": output}


@app.post("/api/agent/git-rollback")
def api_agent_git_rollback():
    with agent_lock:
        if agent_state["running"]:
            raise HTTPException(409, "Builder-Loop läuft gerade – bitte warten.")
    _stop_live_smoke_server("Smoke-Server vor Git-Rollback gestoppt.")
    ok, output = run_git_rollback(BASE)
    with agent_lock:
        agent_state["git_last_action"] = output
    if not ok:
        raise HTTPException(400, output)
    return {"ok": True, "output": output}


if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)