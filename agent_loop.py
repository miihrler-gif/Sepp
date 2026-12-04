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
from pathlib import Path

from openai import OpenAI

from cli_runner import DEFAULT_WORKDIR, run_command, sanitize_output

BASE = DEFAULT_WORKDIR.resolve()
DATA_CONFIG = BASE / "data" / "config.json"
REQ_FILE = BASE / "requirements.md"
MAX_ATTEMPTS = 3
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
        return REQ_FILE.read_text(encoding="utf-8")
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


def extract_file_blocks(raw: str, fallback_rel_path: str = "app.py") -> dict[str, str]:
    """
    Extrahiert Blöcke der Form:
    === FILE: pfad/datei.py ===
    ```...
    code
    ```
    Fällt bei einem einzelnen Codeblock ohne Header auf fallback_rel_path zurück.
    """
    updates: dict[str, str] = {}
    pattern = re.compile(
        r"===\s*FILE:\s*([^\r\n=]+?)\s*===\s*```[a-zA-Z0-9_-]*\s*\r?\n(.*?)```",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for match in pattern.finditer(raw):
        rel_path = match.group(1).strip().replace("\\", "/")
        content = match.group(2).lstrip("\r\n")
        if content and not content.endswith("\n"):
            content += "\n"
        updates[rel_path] = content

    if updates:
        return updates

    single_fence = re.search(r"```[a-zA-Z0-9_-]*\s*\r?\n(.*?)```", raw, flags=re.DOTALL)
    if single_fence:
        content = single_fence.group(1).lstrip("\r\n")
        if content and not content.endswith("\n"):
            content += "\n"
        return {fallback_rel_path.replace("\\", "/"): content}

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
    for rel_path, content in file_contexts.items():
        ctx_parts.append(f"=== FILE: {rel_path} ===\n```\n{content}\n```")
    ctx_text = "\n\n".join(ctx_parts) if ctx_parts else "(Noch keine Datei-Inhalte geladen)"

    resp = client.chat.completions.create(
        model=model,
        max_tokens=6000,
        messages=[
            {
                "role": "system",
                "content": (
                    "Du bist ein präziser Coding-Builder. Du darfst alle Dateien im Projektverzeichnis "
                    "bearbeiten oder neu anlegen. Gib jede geänderte/neue Datei vollständig in diesem Format aus:\n"
                    "=== FILE: relativer/pfad.ext ===\n"
                    "```sprache\n"
                    "<vollständiger Dateiinhalt>\n"
                    "```\n"
                    "Halte alle Anforderungen strikt ein und mache nur notwendige Änderungen."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Anforderungen\n{requirements}\n\n"
                    f"## Verfügbare Dateien im Verzeichnis\n{', '.join(project_files[:80])}\n\n"
                    f"## Konkrete Aufgabe\n{task}\n\n"
                    f"## Bisheriges Feedback / CLI-Ergebnisse\n{sanitize_output(feedback) or 'Keines (erster Versuch)'}\n\n"
                    f"## Relevante aktuelle Dateien\n{ctx_text}"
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
    resp = client.chat.completions.create(
        model=model,
        max_tokens=1000,
        messages=[
            {
                "role": "system",
                "content": (
                    "Du bist ein strenger Supervisor. Prüfe Diff und CLI-/Testergebnisse gegen die Anforderungen. "
                    "Beginne die erste Zeile zwingend mit VERDICT: PASS oder VERDICT: FAIL. "
                    "Danach nenne kurz und konkret die Gründe oder Nachbesserungspunkte."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Anforderungen\n{requirements}\n\n"
                    f"## Code-Diff\n```diff\n{sanitize_output(diff_text) or '(keine Änderungen)'}\n```\n\n"
                    f"## CLI- und Prüfergebnisse\n{sanitize_output(check_output)}"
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
    for h in (hint_files or ["app.py", "cli_runner.py", "static/index.html"]):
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

    print(
        f"\nABBRUCH nach {MAX_ATTEMPTS} Versuchen. Alle Änderungen wurden zurückgesetzt."
    )


if __name__ == "__main__":
    run_loop(
        task="Prüfe chunk_text: Wenn size <= 0 ist, soll ValueError geworfen werden.",
        target_dir=str(BASE),
        hint_files=["app.py"],
    )