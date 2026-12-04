"""
Prototyping Builder -> CLI/Smoke-Start-Loop (max. 3 Versuche, ohne Supervisor).
Unterstützt SEARCH/REPLACE-Patches (=== PATCH: ... ===) und vollständige Dateien
(=== FILE: ... ===), startet die aktualisierte App auf Port 8001 zum Smoke-Check
und kann die Verifikations-Instanz auf Port 8001 kurz bereithalten.
"""
import difflib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from openai import OpenAI

from cli_runner import DEFAULT_WORKDIR, run_command, sanitize_output

BASE = DEFAULT_WORKDIR.resolve()
DATA_CONFIG = BASE / "data" / "config.json"
REQ_FILE = BASE / "requirements.md"
MAX_ATTEMPTS = 3
MAX_CONTEXT_LINES = 140
MAX_FILE_LIST = 20
SMOKE_PORT = 8001
SMOKE_STARTUP_TIMEOUT_SEC = 10.0

ALLOWED_EXECUTABLES = {"python", "python.exe", "pytest", "git", "npm", "node"}
IGNORED_DIRS = {
    ".venv",
    "venv",
    "env",
    ".env",
    "__pycache__",
    ".git",
    ".pytest_cache",
    "data",
    "node_modules",
}


def load_llm_settings() -> tuple[str, str, str]:
    cfg: dict = {}
    if DATA_CONFIG.exists():
        try:
            cfg = json.loads(DATA_CONFIG.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    api_key = (
        cfg.get("api_key")
        or os.environ.get("GROQ_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    )
    base_url = (cfg.get("base_url") or "https://api.groq.com/openai/v1").strip()
    model = (cfg.get("model") or "openai/gpt-oss-120b").strip()
    if not api_key:
        raise RuntimeError(
            "Kein API-Key gefunden (data/config.json, GROQ_API_KEY oder OPENAI_API_KEY)."
        )
    return api_key, base_url, model


def load_requirements() -> str:
    if REQ_FILE.exists():
        return REQ_FILE.read_text(encoding="utf-8")[:600]
    return (
        "- Code muss syntaktisch gültig sein und die App muss ohne Startup-Fehler starten.\n"
        "- Bestehenden Code nicht löschen, außer es wird explizit verlangt.\n"
    )


def resolve_safe_project_file(rel_or_abs_path: str, allowed_root: Path = BASE) -> Path:
    """Stellt sicher, dass die Zieldatei innerhalb von allowed_root und nicht in Ignorier-Ordnern liegt."""
    root = allowed_root.resolve()
    raw = Path(rel_or_abs_path.strip())
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()

    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError(
            f"Pfad außerhalb des erlaubten Verzeichnisses '{root}': {rel_or_abs_path}"
        )

    rel_parts = candidate.relative_to(root).parts
    if any(part.lower() in IGNORED_DIRS for part in rel_parts):
        raise ValueError(
            f"Pfad liegt in einem geschützten Ordner: {rel_or_abs_path}"
        )

    return candidate


def list_editable_files(allowed_root: Path = BASE) -> list[str]:
    root = allowed_root.resolve()
    files: list[str] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part.lower() in IGNORED_DIRS for part in rel_parts):
            continue
        files.append(str(p.relative_to(root)).replace("\\", "/"))
    return sorted(files)


def _trim_lines(content: str, max_lines: int = MAX_CONTEXT_LINES) -> str:
    lines = content.splitlines()
    if len(lines) <= max_lines:
        return content
    head_count = max(35, int(max_lines * 0.6))
    tail_count = max(25, max_lines - head_count)
    head = "\n".join(lines[:head_count])
    tail = "\n".join(lines[-tail_count:])
    omitted = len(lines) - head_count - tail_count
    return f"{head}\n\n... ({omitted} Zeilen ausgelassen) ...\n\n{tail}"


def _normalize_code(code: str) -> str:
    cleaned = code.lstrip("\r\n")
    if cleaned and not cleaned.endswith("\n"):
        cleaned += "\n"
    return cleaned


def _apply_search_replace_blocks(original: str, patch_body: str) -> str:
    """Wendet ein oder mehrere <<<<<<< SEARCH / ======= / >>>>>>> REPLACE Blöcke an."""
    pattern = re.compile(
        r"<{5,}\s*SEARCH\s*\r?\n(.*?)\r?\n={5,}\s*\r?\n(.*?)\r?\n>{5,}\s*REPLACE",
        flags=re.DOTALL,
    )
    matches = list(pattern.finditer(patch_body))
    if not matches:
        raise ValueError("Keine gültigen SEARCH/REPLACE-Blöcke im Patch gefunden.")

    updated = original
    for m in matches:
        search_block = m.group(1)
        replace_block = m.group(2)

        if search_block in updated:
            updated = updated.replace(search_block, replace_block, 1)
            continue

        norm_search = search_block.strip("\r\n")
        if norm_search in updated:
            updated = updated.replace(norm_search, replace_block.strip("\r\n"), 1)
            continue

        escaped = re.escape(norm_search.strip())
        flex_pattern = re.sub(r"(?:\\\s+|\s+)", r"\\s+", escaped)
        flex_match = re.search(flex_pattern, updated)
        if flex_match:
            updated = (
                updated[: flex_match.start()]
                + replace_block.strip("\r\n")
                + updated[flex_match.end() :]
            )
            continue

        raise ValueError(
            f"SEARCH-Block nicht in Zieldatei gefunden:\n{search_block[:300]}"
        )

    return _normalize_code(updated)


def extract_file_updates(
    raw: str,
    allowed_root: Path = BASE,
    fallback_rel_path: str = "app.py",
) -> dict[str, str]:
    """
    Liefert {rel_path: neuer_vollständiger_inhalt} für PATCH- und FILE-Blöcke.
    """
    if not raw or not raw.strip():
        return {}

    updates: dict[str, str] = {}

    patch_header_re = re.compile(
        r"^===\s*PATCH:\s*`?([^\r\n=`]+?)`?\s*===[ \t]*\r?$",
        flags=re.MULTILINE | re.IGNORECASE,
    )
    patch_headers = list(patch_header_re.finditer(raw))
    if patch_headers:
        for idx, m in enumerate(patch_headers):
            rel_path = m.group(1).strip().replace("\\", "/")
            start = m.end()
            end = patch_headers[idx + 1].start() if idx + 1 < len(patch_headers) else len(raw)
            body = raw[start:end]
            target_p = resolve_safe_project_file(rel_path, allowed_root)
            current_text = target_p.read_text(encoding="utf-8") if target_p.exists() else ""
            updates[rel_path] = _apply_search_replace_blocks(current_text, body)

    file_header_re = re.compile(
        r"^===\s*FILE:\s*`?([^\r\n=`]+?)`?\s*===[ \t]*\r?$",
        flags=re.MULTILINE | re.IGNORECASE,
    )
    file_headers = list(file_header_re.finditer(raw))
    if file_headers:
        for idx, m in enumerate(file_headers):
            rel_path = m.group(1).strip().replace("\\", "/")
            if rel_path in updates:
                continue
            start = m.end()
            end = file_headers[idx + 1].start() if idx + 1 < len(file_headers) else len(raw)
            body = raw[start:end].strip()

            fence_match = re.search(
                r"```[a-zA-Z0-9_.-]*[ \t]*\r?\n(.*?)(?:```|\Z)",
                body,
                flags=re.DOTALL,
            )
            code = fence_match.group(1) if fence_match else body
            code = re.sub(r"^```[a-zA-Z0-9_.-]*[ \t]*\r?\n", "", code)
            code = re.sub(r"\r?\n```[ \t]*$", "", code)

            if rel_path and code.strip():
                updates[rel_path] = _normalize_code(code)

    if updates:
        return updates

    if "<<<<<<< SEARCH" in raw and ">>>>>>> REPLACE" in raw:
        target_p = resolve_safe_project_file(fallback_rel_path, allowed_root)
        current_text = target_p.read_text(encoding="utf-8") if target_p.exists() else ""
        return {fallback_rel_path.replace("\\", "/"): _apply_search_replace_blocks(current_text, raw)}

    single_fence = re.search(
        r"```[a-zA-Z0-9_.-]*[ \t]*\r?\n(.*?)(?:```|\Z)",
        raw,
        flags=re.DOTALL,
    )
    if single_fence and single_fence.group(1).strip():
        return {fallback_rel_path.replace("\\", "/"): _normalize_code(single_fence.group(1))}

    return {}


def is_port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def http_ok(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except Exception:
        return False


def spawn_smoke_server(
    allowed_root: Path = BASE,
    port: int = SMOKE_PORT,
) -> subprocess.Popen:
    """Startet die App im Hintergrund auf `port` und gibt den Popen-Prozess zurück."""
    bootstrap_code = (
        "import uvicorn; "
        "import app as app_mod; "
        f"uvicorn.run(app_mod.app, host='127.0.0.1', port={int(port)}, log_level='info')"
    )
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    return subprocess.Popen(
        [sys.executable, "-c", bootstrap_code],
        cwd=str(allowed_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def stop_smoke_server(proc: subprocess.Popen | None) -> str:
    """Beendet den Smoke-Server sauber und sammelt ggf. Rest-Logs ein."""
    if proc is None:
        return ""
    logs = ""
    if proc.poll() is None:
        proc.terminate()
        try:
            out, err = proc.communicate(timeout=4)
            logs = "\n".join(p.strip() for p in (out, err) if p and p.strip())
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate(timeout=3)
            logs = "\n".join(p.strip() for p in (out, err) if p and p.strip())
    else:
        try:
            out, err = proc.communicate(timeout=1)
            logs = "\n".join(p.strip() for p in (out, err) if p and p.strip())
        except Exception:
            pass
    return logs


def run_app_smoke_test(
    allowed_root: Path = BASE,
    port: int = SMOKE_PORT,
    timeout_sec: float = SMOKE_STARTUP_TIMEOUT_SEC,
    keep_running: bool = False,
) -> tuple[bool, str, subprocess.Popen | None]:
    """
    Startet die App temporär auf `port` (z. B. 8001) und prüft, ob sie ohne Absturz startet.
    Wenn `keep_running=False`, wird der Prozess nach der Prüfung wieder beendet.
    """
    app_file = allowed_root / "app.py"
    if not app_file.is_file():
        return False, f"[SMOKE-START] app.py nicht gefunden unter {app_file}", None

    proc = spawn_smoke_server(allowed_root=allowed_root, port=port)
    deadline = time.monotonic() + timeout_sec
    started_ok = False
    reason = ""

    try:
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if exit_code is not None:
                out, err = proc.communicate(timeout=3)
                combined = "\n".join(p.strip() for p in (out, err) if p and p.strip())
                reason = f"Prozess vorzeitig beendet (exit={exit_code}).\n{combined}"
                break

            if is_port_open("127.0.0.1", port) and http_ok(f"http://127.0.0.1:{port}/api/config"):
                started_ok = True
                reason = f"App erfolgreich auf http://127.0.0.1:{port} gestartet."
                break

            time.sleep(0.25)

        if not started_ok and not reason:
            reason = f"Timeout ({timeout_sec}s): App hat auf Port {port} nicht rechtzeitig geantwortet."
    finally:
        if not started_ok or not keep_running:
            extra_logs = stop_smoke_server(proc)
            if not started_ok and extra_logs and extra_logs not in reason:
                reason = f"{reason}\n{extra_logs}".strip()
            proc = None

    status_tag = "ok=True" if started_ok else "ok=False"
    return started_ok, sanitize_output(f"[SMOKE-START port={port} | {status_tag}]\n{reason}"), proc


def run_cli_checks(
    modified_files: list[Path],
    allowed_root: Path = BASE,
    extra_commands: list[str | list[str]] | None = None,
    run_smoke_start: bool = True,
    keep_smoke_running: bool = False,
) -> tuple[bool, str, subprocess.Popen | None]:
    """Prüft .py-Dateien per py_compile, optionale Zusatzbefehle und startet die App testweise."""
    commands: list[str | list[str]] = []
    for f in modified_files:
        if f.suffix.lower() == ".py":
            rel_f = str(f.relative_to(allowed_root))
            commands.append([sys.executable, "-m", "py_compile", rel_f])

    if extra_commands:
        commands.extend(extra_commands)

    sections: list[str] = []
    all_ok = True
    live_proc: subprocess.Popen | None = None

    for cmd in commands:
        res = run_command(
            cmd,
            workdir=allowed_root,
            timeout_sec=60,
            allowed_executables=ALLOWED_EXECUTABLES,
        )
        header = (
            f"[CMD: {' '.join(res.command)} | exit={res.returncode} | "
            f"duration={res.duration_sec:.2f}s | ok={res.ok}]"
        )
        body = (
            "\n".join(part for part in (res.stdout.strip(), res.stderr.strip()) if part)
            or "(keine Ausgabe)"
        )
        sections.append(f"{header}\n{body}")
        if not res.ok:
            all_ok = False
            break

    if all_ok and run_smoke_start:
        smoke_ok, smoke_log, live_proc = run_app_smoke_test(
            allowed_root=allowed_root,
            port=SMOKE_PORT,
            keep_running=keep_smoke_running,
        )
        sections.append(smoke_log)
        if not smoke_ok:
            all_ok = False

    if not sections:
        return True, "[Keine Checks ausgeführt]", None

    return all_ok, sanitize_output("\n\n".join(sections)), live_proc


def call_builder(
    client: OpenAI,
    model: str,
    task: str,
    requirements: str,
    project_files: list[str],
    file_contexts: dict[str, str],
    feedback: str,
) -> str:
    ctx_parts: list[str] = []
    for rel_path, content in list(file_contexts.items())[:2]:
        trimmed = _trim_lines(content, MAX_CONTEXT_LINES)
        ctx_parts.append(f"=== FILE: {rel_path} ===\n```\n{trimmed}\n```")
    ctx_text = "\n\n".join(ctx_parts) if ctx_parts else "(Keine Datei-Inhalte geladen)"
    trimmed_feedback = sanitize_output(feedback)[:1200] if feedback else "Keines (erster Versuch)"

    resp = client.chat.completions.create(
        model=model,
        max_tokens=2500,
        messages=[
            {
                "role": "system",
                "content": (
                    "Du bist ein präziser Coding-Builder im Prototyping-Modus. "
                    "Ändere bestehende Dateien mit gezielten Patches (kein Rest der Datei weglassen!):\n"
                    "=== PATCH: relativer/pfad.ext ===\n"
                    "<<<<<<< SEARCH\n"
                    "<exakte bestehende Zeilen>\n"
                    "=======\n"
                    "<neue/ersetzte Zeilen>\n"
                    ">>>>>>> REPLACE\n\n"
                    "Für komplett neue Dateien nutze:\n"
                    "=== FILE: neuer/pfad.ext ===\n"
                    "```\n"
                    "<vollständiger Inhalt>\n"
                    "```"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Anforderungen\n{requirements}\n\n"
                    f"## Dateien\n{', '.join(project_files[:MAX_FILE_LIST])}\n\n"
                    f"## Aufgabe\n{task}\n\n"
                    f"## Feedback\n{trimmed_feedback}\n\n"
                    f"## Aktuelle Datei-Auszüge\n{ctx_text}"
                ),
            },
        ],
    )
    return resp.choices[0].message.content or ""


def call_supervisor(
    client: OpenAI,
    model: str,
    requirements: str,
    diff_text: str,
    check_output: str,
) -> tuple[bool, str]:
    """Prototyping: Supervisor deaktiviert, gibt immer PASS zurück."""
    return True, "VERDICT: PASS (Supervisor im Prototyping-Modus deaktiviert)"


def run_loop(
    task: str,
    target_dir: str | None = None,
    hint_files: list[str] | None = None,
    extra_commands: list[str | list[str]] | None = None,
) -> None:
    root = Path(target_dir).resolve() if target_dir else BASE
    if not root.is_relative_to(BASE):
        raise ValueError(f"Verzeichnis muss innerhalb von {BASE} liegen: {root}")

    api_key, base_url, model = load_llm_settings()
    client = OpenAI(api_key=api_key, base_url=base_url)
    requirements = load_requirements()
    project_files = list_editable_files(root)

    initial_contexts: dict[str, str] = {}
    for h in (hint_files or ["app.py"])[:2]:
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
        print(f"\n=== Versuch {attempt}/{MAX_ATTEMPTS} ===")
        raw_out = call_builder(
            client, model, task, requirements, project_files, initial_contexts, feedback
        )

        try:
            file_updates = extract_file_updates(
                raw_out, allowed_root=root, fallback_rel_path=fallback_file
            )
        except Exception as exc:
            feedback = f"Patch/Block konnte nicht angewendet werden: {exc}"
            print(feedback)
            continue

        if not file_updates:
            feedback = (
                "Der Builder hat keinen gültigen PATCH- oder FILE-Block geliefert. "
                "Nutze === PATCH: pfad === mit <<<<<<< SEARCH / ======= / >>>>>>> REPLACE."
            )
            print(feedback)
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
        checks_ok, check_output, _ = run_cli_checks(
            modified_paths,
            allowed_root=root,
            extra_commands=extra_commands,
            run_smoke_start=True,
            keep_smoke_running=False,
        )
        print(check_output)

        sup_ok, sup_report = call_supervisor(
            client, model, requirements, diff_text, check_output
        )
        print(f"[Supervisor]\n{sup_report}")

        if checks_ok and sup_ok:
            print(f"\nERFOLG in Versuch {attempt}. Änderungen behalten.")
            return

        for p, old_c in snapshots.items():
            if old_c is None:
                if p.exists():
                    p.unlink()
            else:
                p.write_text(old_c, encoding="utf-8")

        feedback = f"CLI-Checks OK: {checks_ok}\n{check_output}"
        if attempt < MAX_ATTEMPTS:
            time.sleep(2) #test

    print(
        f"\nABBRUCH nach {MAX_ATTEMPTS} Versuchen. Alle Änderungen wurden zurückgesetzt."
    )

def get_git_status(allowed_root: Path = BASE) -> tuple[bool, str]:
        root = allowed_root.resolve()
        res = run_command(
            ["git", "status", "--short"],
            workdir=root,
            timeout_sec=20,
            allowed_executables=ALLOWED_EXECUTABLES,
        )
        out = "\n".join(p.strip() for p in (res.stdout, res.stderr) if p and p.strip())
        return res.ok, sanitize_output(out or "(keine uncommitteten Änderungen)")


def run_git_commit(message: str, allowed_root: Path = BASE) -> tuple[bool, str]:
    """Staged alle Änderungen und erstellt einen Git-Commit."""
    root = allowed_root.resolve()
    clean_msg = (message or "").strip() or "Agent-Iteration committet"

    add_res = run_command(
        ["git", "add", "-A"],
        workdir=root,
        timeout_sec=20,
        allowed_executables=ALLOWED_EXECUTABLES,
    )
    if not add_res.ok:
        err = "\n".join(p.strip() for p in (add_res.stdout, add_res.stderr) if p and p.strip())
        return False, sanitize_output(f"git add fehlgeschlagen:\n{err}")

    commit_res = run_command(
        ["git", "commit", "-m", clean_msg],
        workdir=root,
        timeout_sec=20,
        allowed_executables=ALLOWED_EXECUTABLES,
    )
    out = "\n".join(p.strip() for p in (commit_res.stdout, commit_res.stderr) if p and p.strip())
    return commit_res.ok, sanitize_output(out or ("Commit erstellt." if commit_res.ok else "Commit fehlgeschlagen."))


def run_git_rollback(allowed_root: Path = BASE) -> tuple[bool, str]:
    """Setzt alle getrackten und ungetrackten Änderungen auf den letzten Commit (HEAD) zurück."""
    root = allowed_root.resolve()

    reset_res = run_command(
        ["git", "reset", "--hard", "HEAD"],
        workdir=root,
        timeout_sec=20,
        allowed_executables=ALLOWED_EXECUTABLES,
    )
    if not reset_res.ok:
        err = "\n".join(p.strip() for p in (reset_res.stdout, reset_res.stderr) if p and p.strip())
        return False, sanitize_output(f"git reset --hard HEAD fehlgeschlagen:\n{err}")

    clean_res = run_command(
        ["git", "clean", "-fd", "-e", "data/", "-e", ".venv/"],
        workdir=root,
        timeout_sec=20,
        allowed_executables=ALLOWED_EXECUTABLES,
    )
    parts = [
        p.strip()
        for p in (reset_res.stdout, reset_res.stderr, clean_res.stdout, clean_res.stderr)
        if p and p.strip()
    ]
    ok = reset_res.ok and clean_res.ok
    return ok, sanitize_output("\n".join(parts) or "Rollback auf HEAD abgeschlossen.")


if __name__ == "__main__":
    run_loop(
        task="Füge eine Start-Log-Nachricht in app.py ein.",
        target_dir=str(BASE),
        hint_files=["app.py"],
    )