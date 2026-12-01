"""Narrative baskets, defined by a mechanical rule over a DATED taxonomy (no hindsight).

``ai_trade_v1`` (frozen 2026-11-30) is derived from the hand-curated v4 theme map, whose file
was last written 2026-06-03, four months before the 2026-10/11 AI correction. Nothing here was
chosen by looking at which names fell:

* core themes = every v4 theme whose June ``industry_group`` is Semiconductors, AI Infrastructure
  or Networking (definition file), each mapped to a display subgroup;
* hyperscalers = v4 ``mega_cap_platforms`` names that are ALSO in a core theme or ``ai_apps_agents``
  (the v4 mega-cap theme also holds JPM, LLY, COST, which are not the AI trade);
* ``neocloud`` = cloud_neocloud minus mega_cap_platforms (v4 lists AMZN/GOOGL/META there as
  secondary memberships; they are the hyperscalers subgroup);
* adjacent (tracked, not in the core): ``ai_power`` = v4 nuclear_uranium plus power_grid names that
  are also in nuclear_uranium / cloud_neocloud (regulated utilities and the general industrials of
  datacenter_infra stay out; the latter are already in datacenter_physical);
  ``ai_software`` = v4 ai_apps_agents.

Membership counts theme_1..theme_3; ETFs are excluded. The source files' SHA-256 are recorded so a
later edit of the taxonomy cannot silently change a frozen basket.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
V4_MAP = REPO / "themes/theme_expansion_legacy/data/theme_map_v4.csv"
V4_DEF = REPO / "themes/theme_expansion_legacy/data/theme_definition_v4.csv"
CORE_INDUSTRY_GROUPS = ("Semiconductors", "AI Infrastructure", "Networking")
SUBGROUP_OF_THEME = {
    "semis_compute": "compute_semis", "ai_infrastructure": "compute_semis",
    "advanced_packaging": "compute_semis", "foundry": "compute_semis", "eda": "compute_semis",
    "semicap_equipment": "semicap_memory", "memory_storage": "semicap_memory",
    "networking_optical": "networking_optical",
    "cloud_neocloud": "neocloud",
    "datacenter_infra": "datacenter_physical", "cooling": "datacenter_physical",
    "datacenter_reits_towers": "datacenter_physical",
}
AI_TRADE_V1 = "ai_trade_v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _members(theme_map: pd.DataFrame, themes) -> set[str]:
    themes = set(themes)
    hit = theme_map[["theme_1", "theme_2", "theme_3"]].isin(themes).any(axis=1)
    return set(theme_map.loc[hit, "ticker"].astype(str).str.upper())


def build_ai_trade_v1(map_path: Path = V4_MAP, def_path: Path = V4_DEF) -> dict:
    """The frozen ai_trade_v1 basket: {version, sources, core, subgroups, adjacent}."""
    tm = pd.read_csv(map_path)
    tm = tm[tm["asset_type"].astype(str).str.lower() == "stock"]
    td = pd.read_csv(def_path)
    core_themes = sorted(td.loc[td["industry_group"].isin(CORE_INDUSTRY_GROUPS), "theme"])
    unmapped = [t for t in core_themes if t not in SUBGROUP_OF_THEME]
    if unmapped:
        raise ValueError(f"core v4 themes without a subgroup mapping: {unmapped}")
    subgroups: dict[str, set[str]] = {}
    for th in core_themes:
        subgroups.setdefault(SUBGROUP_OF_THEME[th], set()).update(_members(tm, [th]))
    mega = _members(tm, ["mega_cap_platforms"])
    subgroups["neocloud"] = subgroups["neocloud"] - mega
    core = set().union(*subgroups.values())
    subgroups["hyperscalers"] = mega & (core | _members(tm, ["cloud_neocloud", "ai_apps_agents"]))
    core |= subgroups["hyperscalers"]
    power_link = _members(tm, ["nuclear_uranium", "cloud_neocloud"])
    adjacent = {
        "ai_power": _members(tm, ["nuclear_uranium"]) | (_members(tm, ["power_grid_electrification"]) & power_link),
        "ai_software": _members(tm, ["ai_apps_agents"]),
    }
    return {
        "version": AI_TRADE_V1,
        "frozen": "2026-11-30",
        "rule": "v4 themes with June industry_group in " + ", ".join(CORE_INDUSTRY_GROUPS)
                + "; neocloud excludes mega_cap_platforms; hyperscalers = mega_cap_platforms & (core | "
                "cloud_neocloud | ai_apps_agents); see module docstring",
        "sources": {str(map_path.relative_to(REPO)): _sha256(map_path), str(def_path.relative_to(REPO)): _sha256(def_path)},
        "core_themes": core_themes,
        "core": sorted(core),
        "subgroups": {k: sorted(v) for k, v in sorted(subgroups.items())},
        "adjacent": {k: sorted(v) for k, v in sorted(adjacent.items())},
    }
