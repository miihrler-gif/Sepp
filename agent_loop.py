"""
Multi-Datei Builder -> CLI/Test -> Supervisor-Loop (max. 3 Versuche).
Erlaubt Änderungen an Dateien innerhalb des Projektverzeichnisses
(außer .venv, venv, env, .env, __pycache__, .git, .pytest_cache, data, node_modules).
"""
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path

from openai import OpenAI

from cli_runner import DEFAULT_WORKDIR, run_command, sanitize_output

BASE = DEFAULT_WORKDIR.resolve()
DATA_CONFIG = BASE / "data" / "config.json"
REQ_FILE = BASE / "requirements.md"
MAX_ATTEMPTS = 3
MAX_CONTEXT_LINES = 220
MAX_FILE_LIST = 25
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
    base_url = (cfg.get("base_url") or "[https://api.groq.com/openai/v1](https://api.groq.com/openai/v1)").strip()
    model = (cfg.get("model") or "openai/gpt-oss-120b").strip()
    if not api_key:
        raise RuntimeError(
            "Kein API-Key gefunden (data/config.json, GROQ_API_KEY oder OPENAI_API_KEY)."
        )
    return api_key, base_url, model


def load_requirements() -> str:
    if REQ_FILE.exists():
        return REQ_FILE.read_text(encoding="utf-8")[:1500]
    return (
        "- Code muss syntaktisch gültig sein und bestehende Funktionen nicht brechen.\n"
        "- Änderungen sollen innerhalb des Projektverzeichnisses bleiben und sauber nachvollziehbar sein.\n"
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
    kept = "\n".join(lines[:max_lines])
    return f"{kept}\n... (gekürzt: {len(lines) - max_lines} weitere Zeilen)"


def _normalize_code(code: str) -> str:
    cleaned = code.lstrip("\r\n")
    if cleaned and not cleaned.endswith("\n"):
        cleaned += "\n"
    return cleaned


def extract_file_blocks(raw: str, fallback_rel_path: str = "app.py") -> dict[str, str]:
    """
    Extrahiert Dateiblöcke aus Builder-Antworten:
    1. === FILE: pfad === gefolgt von ```...``` (mit optionalen Leerzeilen dazwischen)
    2. === FILE: pfad === bis zum nächsten === FILE: ... === oder Ende (auch ohne ```)
    3. Fallback auf einzelnen ```...```-Block mit fallback_rel_path
    """
    if not raw or not raw.strip():
        return {}

    updates: dict[str, str] = {}

    # Variante 1: === FILE: path === ... ```lang\n...\n```
    fenced_pattern = re.compile(
        r"===\s*FILE:\s*([^\r\n=]+?)\s*===[\s\r\n]*```[a-zA-Z0-9_.-]*[ \t]*\r?\n(.*?)```",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for match in fenced_pattern.finditer(raw):
        rel_path = match.group(1).strip().strip("`'\"").replace("\\", "/")
        if rel_path:
            updates[rel_path] = _normalize_code(match.group(2))

    if updates:
        return updates

    # Variante 2: === FILE: path === ohne Codefences bis zum nächsten Header oder Ende
    header_pattern = re.compile(
        r"^===\s*FILE:\s*([^\r\n=]+?)\s*===[ \t]*\r?$",
        flags=re.MULTILINE | re.IGNORECASE,
    )
    headers = list(header_pattern.finditer(raw))
    if headers:
        for idx, h_match in enumerate(headers):
            rel_path = h_match.group(1).strip().strip("`'\"").replace("\\", "/")
            start = h_match.end()
            end = headers[idx + 1].start() if idx + 1 < len(headers) else len(raw)
            chunk = raw[start:end].strip()
            # Falls innerhalb des Abschnitts doch ``` steht, inneren Inhalt nehmen
            inner_fence = re.search(
                r"```[a-zA-Z0-9_.-]*[ \t]*\r?\n(.*?)```", chunk, flags=re.DOTALL
            )
            if inner_fence:
                chunk = inner_fence.group(1)
            else:
                chunk = re.sub(r"^```[a-zA-Z0-9_.-]*[ \t]*\r?\n", "", chunk)
                chunk = re.sub(r"\r?\n```[ \t]*$", "", chunk)
            if rel_path and chunk.strip():
                updates[rel_path] = _normalize_code(chunk)
        if updates:
            return updates

    # Variante 3: Einzelner ```...```-Block als Fallback
    single_fence = re.search(
        r"```[a-zA-Z0-9_.-]*[ \t]*\r?\n(.*?)```", raw, flags=re.DOTALL
    )
    if single_fence:
        content = single_fence.group(1)
        if content.strip():
            return {fallback_rel_path.replace("\\", "/"): _normalize_code(content)}

    return {}


def run_cli_checks(
    modified_files: list[Path],
    allowed_root: Path = BASE,
    extra_commands: list[str | list[str]] | None = None,
) -> tuple[bool, str]:
    """Prüft alle geänderten .py-Dateien per py_compile sowie optionale Zusatzbefehle."""
    commands: list[str | list[str]] = []
    for f in modified_files:
        if f.suffix.lower() == ".py":
            rel_f = str(f.relative_to(allowed_root))
            commands.append([sys.executable, "-m", "py_compile", rel_f])

    if extra_commands:
        commands.extend(extra_commands)

    if not commands:
        return True, "[Keine CLI-Checks nötig – keine .py-Dateien oder Zusatzbefehle angegeben]"

    sections: list[str] = []
    all_ok = True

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

    return all_ok, sanitize_output("\n\n".join(sections))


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
    for rel_path, content in list(file_contexts.items())[:3]:
        trimmed = _trim_lines(content, MAX_CONTEXT_LINES)
        ctx_parts.append(f"=== FILE: {rel_path} ===\n```\n{trimmed}\n```")
    ctx_text = "\n\n".join(ctx_parts) if ctx_parts else "(Keine Datei-Inhalte geladen)"
    trimmed_feedback = sanitize_output(feedback)[:1800] if feedback else "Keines (erster Versuch)"

    resp = client.chat.completions.create(
        model=model,
        max_tokens=3500,
        messages=[
            {
                "role": "system",
                "content": (
                    "Du bist ein präziser Coding-Builder. Du darfst Dateien im Projektverzeichnis "
                    "bearbeiten oder neu anlegen. Antworte IMMER mit mindestens einem Dateiblock im exakten Format:\n"
                    "=== FILE: relativer/pfad.ext ===\n"
                    "```\n"
                    "<vollständiger Dateiinhalt ohne Auslassungen>\n"
                    "```\n"
                    "WICHTIG: Schreibe niemals Platzhalter wie '# implementation omitted', '# unchanged' oder 'pass' "
                    "anstelle von bestehendem Code. Gib jede bearbeitete Datei vollständig und lauffähig aus."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Anforderungen\n{requirements}\n\n"
                    f"## Dateien im Verzeichnis\n{', '.join(project_files[:MAX_FILE_LIST])}\n\n"
                    f"## Aufgabe\n{task}\n\n"
                    f"## Bisheriges Feedback\n{trimmed_feedback}\n\n"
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
    trimmed_diff = sanitize_output(diff_text)[:2500] or "(keine Änderungen)"
    trimmed_checks = sanitize_output(check_output)[:1500]

    resp = client.chat.completions.create(
        model=model,
        max_tokens=600,
        messages=[
            {
                "role": "system",
                "content": (
                    "Du bist ein strenger Supervisor. Prüfe Diff und CLI-Ergebnisse gegen die Anforderungen. "
                    "Beginne die erste Zeile zwingend mit VERDICT: PASS oder VERDICT: FAIL. "
                    "Danach nenne kurz und konkret die Gründe oder Nachbesserungspunkte."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Anforderungen\n{requirements}\n\n"
                    f"## Code-Diff\n```diff\n{trimmed_diff}\n```\n\n"
                    f"## CLI-Ergebnisse\n{trimmed_checks}"
                ),
            },
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    passed = bool(
        re.search(r"^VERDICT:\s*PASS\b", text, flags=re.MULTILINE | re.IGNORECASE)
    )
    return passed, text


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
    for h in (hint_files or ["agent_loop.py"])[:3]:
        try:
            p = resolve_safe_project_file(h, root)
            if p.is_file():
                initial_contexts[str(p.relative_to(root)).replace("\\", "/")] = p.read_text(
                    encoding="utf-8"
                )
        except Exception:
            continue

    feedback = ""
    fallback_file = hint_files[0] if hint_files else "agent_loop.py"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\n=== Versuch {attempt}/{MAX_ATTEMPTS} ===")
        raw_out = call_builder(
            client, model, task, requirements, project_files, initial_contexts, feedback
        )
        file_updates = extract_file_blocks(raw_out, fallback_rel_path=fallback_file)

        if not file_updates:
            feedback = (
                "Der Builder hat keinen gültigen Codeblock geliefert. "
                "Nutze === FILE: pfad === mit ```...```."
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
        checks_ok, check_output = run_cli_checks(
            modified_paths, allowed_root=root, extra_commands=extra_commands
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

        feedback = f"CLI-Checks OK: {checks_ok}\n{check_output}\n\nSupervisor:\n{sup_report}"
        if attempt < MAX_ATTEMPTS:
            time.sleep(3)

    print(
        f"\nABBRUCH nach {MAX_ATTEMPTS} Versuchen. Alle Änderungen wurden zurückgesetzt."
    )


if __name__ == "__main__":
    run_loop(
        task="Prüfe chunk_text: Wenn size <= 0 ist, soll ValueError geworfen werden.",
        target_dir=str(BASE),
        hint_files=["app.py"],
    )