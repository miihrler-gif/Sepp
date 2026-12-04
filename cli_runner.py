"""
Kontrollierte Ausführung von Kommandozeilen-Befehlen für den Coding-Agenten.
"""
from __future__ import annotations

import logging
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("coding_agent.cli")

DEFAULT_WORKDIR = Path(r"C:\dev\coding-agent")
DEFAULT_TIMEOUT_SEC = 60
MAX_OUTPUT_CHARS = 12_000

# Einfache Muster zum Maskieren sensibler Werte in Logs/Ausgaben
_SECRET_PATTERNS = [
    re.compile(r"\b(gsk_[A-Za-z0-9_\-]{10,})\b"),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{10,})\b"),
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{8,})['\"]?"),
]

# Offensichtlich gefährliche Befehle blockieren (keine Sicherheits-Vollgarantie, aber klare Leitplanke)
_BLOCKED_PATTERNS = [
    re.compile(r"(?i)\b(rm\s+-rf\s+/|format\s+[a-z]:|diskpart|shutdown|reboot|mkfs)\b"),
]


@dataclass
class CommandResult:
    command: list[str]
    cwd: str
    returncode: int
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool = False
    blocked: bool = False

    @property
    def ok(self) -> bool:
        return not self.blocked and not self.timed_out and self.returncode == 0

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "cwd": self.cwd,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_sec": round(self.duration_sec, 3),
            "timed_out": self.timed_out,
            "blocked": self.blocked,
            "ok": self.ok,
        }


def sanitize_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Maskiert mögliche Keys/Tokens und begrenzt sehr lange Ausgaben."""
    cleaned = text or ""
    for pat in _SECRET_PATTERNS:
        if pat.groups == 1:
            cleaned = pat.sub(r"***REDACTED***", cleaned)
        else:
            cleaned = pat.sub(r"\1=***REDACTED***", cleaned)

    if len(cleaned) > limit:
        half = limit // 2
        cleaned = (
            f"{cleaned[:half]}\n\n"
            f"... [Ausgabe gekürzt: {len(cleaned) - limit} Zeichen ausgelassen] ...\n\n"
            f"{cleaned[-half:]}"
        )
    return cleaned


def _resolve_workdir(workdir: Path | str | None, base_dir: Path = DEFAULT_WORKDIR) -> Path:
    base_resolved = base_dir.resolve()
    if workdir is None:
        return base_resolved

    candidate = Path(workdir)
    if not candidate.is_absolute():
        candidate = base_resolved / candidate
    resolved = candidate.resolve()

    # Nur Arbeitsverzeichnisse innerhalb von DEFAULT_WORKDIR erlauben
    if resolved != base_resolved and base_resolved not in resolved.parents:
        raise ValueError(f"Arbeitsverzeichnis außerhalb des Projekts nicht erlaubt: {resolved}")
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"Arbeitsverzeichnis existiert nicht: {resolved}")
    return resolved


def normalize_command(command: str | list[str]) -> list[str]:
    if isinstance(command, str):
        parts = shlex.split(command.strip(), posix=False)
    elif isinstance(command, list) and all(isinstance(x, str) for x in command):
        parts = [x.strip() for x in command if x.strip()]
    else:
        raise TypeError("Befehl muss ein String oder eine Liste von Strings sein.")

    if not parts:
        raise ValueError("Leerer Befehl ist nicht erlaubt.")
    return parts


def run_command(
    command: str | list[str],
    workdir: Path | str | None = None,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    allowed_executables: set[str] | None = None,
) -> CommandResult:
    """
    Führt einen Kommandozeilen-Befehl kontrolliert aus.
    Nutzt standardmäßig shell=False, um Shell-Injection zu vermeiden.
    """
    start = time.perf_counter()
    cwd_path = _resolve_workdir(workdir)
    cmd_list = normalize_command(command)
    joined_preview = sanitize_output(" ".join(cmd_list))

    # Blockliste prüfen
    if any(p.search(joined_preview) for p in _BLOCKED_PATTERNS):
        log.warning("Blockierter Befehl abgelehnt: %s", joined_preview)
        return CommandResult(
            command=cmd_list,
            cwd=str(cwd_path),
            returncode=-1,
            stdout="",
            stderr="Befehl wurde aus Sicherheitsgründen blockiert.",
            duration_sec=time.perf_counter() - start,
            blocked=True,
        )

    # Optionaler Whitelist-Check auf den Basisnamen des Executables (z. B. {"python", "python.exe", "pytest"})
    exe_name = Path(cmd_list[0]).name.lower()
    if allowed_executables is not None:
        allowed_lower = {x.lower() for x in allowed_executables}
        if exe_name not in allowed_lower:
            msg = f"Executable '{cmd_list[0]}' ist nicht in der erlaubten Liste: {sorted(allowed_lower)}"
            log.warning(msg)
            return CommandResult(
                command=cmd_list,
                cwd=str(cwd_path),
                returncode=-1,
                stdout="",
                stderr=msg,
                duration_sec=time.perf_counter() - start,
                blocked=True,
            )

    log.info("Starte Befehl in %s (timeout=%ss): %s", cwd_path, timeout_sec, joined_preview)

    try:
        proc = subprocess.run(
            cmd_list,
            cwd=str(cwd_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            shell=False,
        )
        duration = time.perf_counter() - start
        out = sanitize_output(proc.stdout)
        err = sanitize_output(proc.stderr)
        log.info("Befehl beendet (exit=%d, %.2fs): %s", proc.returncode, duration, joined_preview)
        return CommandResult(
            command=cmd_list,
            cwd=str(cwd_path),
            returncode=proc.returncode,
            stdout=out,
            stderr=err,
            duration_sec=duration,
        )
    except subprocess.TimeoutExpired as exc:
        duration = time.perf_counter() - start
        out = sanitize_output((exc.stdout or "") if isinstance(exc.stdout, str) else "")
        err = sanitize_output((exc.stderr or "") if isinstance(exc.stderr, str) else "")
        log.warning("Befehl nach %.1fs abgebrochen (Timeout): %s", timeout_sec, joined_preview)
        return CommandResult(
            command=cmd_list,
            cwd=str(cwd_path),
            returncode=124,
            stdout=out,
            stderr=f"Timeout nach {timeout_sec} Sekunden.\n{err}".strip(),
            duration_sec=duration,
            timed_out=True,
        )
    except FileNotFoundError as exc:
        duration = time.perf_counter() - start
        return CommandResult(
            command=cmd_list,
            cwd=str(cwd_path),
            returncode=127,
            stdout="",
            stderr=f"Befehl/Datei nicht gefunden: {exc}",
            duration_sec=duration,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    res = run_command(
        ["python", "-m", "py_compile", "app.py"],
        allowed_executables={"python", "python.exe", "pytest", "git"},
    )
    print("OK:", res.ok, "| Exit:", res.returncode, "| Dauer:", round(res.duration_sec, 3), "s")
    if res.stdout:
        print("STDOUT:\n", res.stdout)
    if res.stderr:
        print("STDERR:\n", res.stderr)