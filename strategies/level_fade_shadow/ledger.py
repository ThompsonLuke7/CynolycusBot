"""Per-session ledger files.

Data/research/level_fade_shadow/<phase>/<version>/<session>.json, one file per session holding the
session record and its trades. Forward files are written once (temp file + rename) and never
overwritten. Development files (sessions before the version's forward_from) can be rebuilt with
--backfill, because they are where the rule is designed.
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

from strategies.level_fade_shadow.config import RuleConfig, is_sealed
from strategies.level_fade_shadow.data import OUT_ROOT


def phase(session: date, cfg: RuleConfig) -> str:
    if is_sealed(session):
        raise ValueError(f"{session} is in the sealed Oct-Nov 2026 window; it is never replayed")
    return "forward" if session >= cfg.forward_from else "dev"


def path_for(session: date, cfg: RuleConfig, root: Path = OUT_ROOT) -> Path:
    return root / phase(session, cfg) / cfg.version.replace("@", "_v") / f"{session.isoformat()}.json"


def exists(session: date, cfg: RuleConfig, root: Path = OUT_ROOT) -> bool:
    return path_for(session, cfg, root).exists()


def write(session: date, cfg: RuleConfig, record: dict, root: Path = OUT_ROOT) -> Path:
    path = path_for(session, cfg, root)
    if path.exists() and phase(session, cfg) == "forward":
        raise FileExistsError(f"forward ledger {path} already exists; forward sessions are never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str))
    os.replace(tmp, path)
    return path


def load(cfg: RuleConfig, phase_name: str, root: Path = OUT_ROOT) -> list[dict]:
    folder = root / phase_name / cfg.version.replace("@", "_v")
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
