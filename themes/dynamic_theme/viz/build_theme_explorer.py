"""Build an interactive 3D theme explorer from the dynamic-theme outputs.

Reads the latest theme registry, relationships, and ticker memberships and writes
a single self-contained HTML file (data embedded inline) that opens directly in a
browser — no server required.

Re-run after the dynamic theme pipeline regenerates its outputs:

    python -m themes.dynamic_theme.viz.build_theme_explorer

Output: themes/dynamic_theme/viz/theme_explorer.html, plus this week's payload
and summary in the weekly archive (see weekly_archive.py), which the page reads
to show past weeks.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from themes.dynamic_theme.viz import weekly_archive

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[3]
_OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
_REGISTRY_PATH = _OUTPUTS / "theme_registry.parquet"
_RELATIONSHIPS_PATH = _OUTPUTS / "theme_relationships.parquet"
_MEMBERSHIP_PATH = _OUTPUTS / "ticker_theme_membership.parquet"
_MEMBERSHIP_HISTORY_PATH = _OUTPUTS / "ticker_theme_membership_history.parquet"
_PENDING_REGISTRY_PATH = _OUTPUTS / "pending_theme_registry.parquet"
_PENDING_MEMBERSHIP_PATH = _OUTPUTS / "pending_theme_membership.parquet"
_PENDING_PROFILES_PATH = _OUTPUTS / "pending_theme_profiles.parquet"
_ASSIGNMENTS_CSV = _OUTPUTS / "ticker_theme_assignments.csv"
_FEATURES_PATH = _OUTPUTS / "ticker_theme_features.parquet"
_PROFILES_PATH = _REPO / "signals" / "news" / "data" / "processed" / "ticker_profiles.parquet"
_HTML_OUT = Path(__file__).resolve().parent / "theme_explorer.html"

_MAX_MEMBERS = 80
_TOP_K_PER_TICKER = 6


def _safe_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(v) for v in val]
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except Exception:
            pass
    return []


def _latest(df: pd.DataFrame) -> pd.DataFrame:
    if "date" in df.columns and df["date"].notna().any():
        return df[df["date"] == df["date"].max()].copy()
    return df


def _published_primary() -> dict[str, tuple[str, float]]:
    """{ticker: (primary_theme, score)} as published by step09 -- the same
    business-type assignment every other consumer reads. Unclassified tickers
    map to a theme that is not a node, so they are primary members of nothing.
    Empty when the features file is absent (caller falls back to nearest theme)."""
    if not _FEATURES_PATH.exists():
        return {}
    feats = _latest(pd.read_parquet(_FEATURES_PATH, columns=["ticker", "date", "primary_theme", "membership_score"]))
    return {
        str(t): (str(theme), float(score) if pd.notna(score) else 0.0)
        for t, theme, score in zip(feats["ticker"], feats["primary_theme"], feats["membership_score"])
    }


def _published_at(as_of: str | None) -> str | None:
    """UTC time the theme run published its memberships for `as_of`: the moment
    the map's data were final (step08's available_at)."""
    if not as_of or not _MEMBERSHIP_HISTORY_PATH.exists():
        return None
    hist = pd.read_parquet(_MEMBERSHIP_HISTORY_PATH, columns=["as_of", "available_at"])
    rows = hist[hist["as_of"].astype(str) == as_of]
    return None if rows.empty else pd.Timestamp(rows["available_at"].max()).isoformat()


def _membership_from_parquet(valid_themes: set[str]) -> dict[str, list[tuple[str, float]]]:
    if _MEMBERSHIP_PATH.exists():
        mem = _latest(pd.read_parquet(_MEMBERSHIP_PATH))
        mem = mem[mem["theme"].isin(valid_themes)]
        out: dict[str, list[tuple[str, float]]] = {}
        for ticker, grp in mem.groupby("ticker"):
            ranked = grp.sort_values("membership_score", ascending=False)
            out[str(ticker)] = [
                (str(t), float(s))
                for t, s in zip(ranked["theme"][:_TOP_K_PER_TICKER], ranked["membership_score"][:_TOP_K_PER_TICKER])
            ]
        return out

    if _ASSIGNMENTS_CSV.exists():
        asg = pd.read_csv(_ASSIGNMENTS_CSV)
        out = {}
        theme_cols = [c for c in asg.columns if c.startswith("theme_")]
        for _, row in asg.iterrows():
            pairs = []
            for tc in theme_cols:
                theme = row.get(tc)
                if isinstance(theme, str) and theme in valid_themes:
                    pairs.append((theme, float(row.get(tc.replace("theme_", "score_"), 0.0) or 0.0)))
            out[str(row["ticker"])] = pairs
        return out

    return {}


def _market_caps() -> dict[str, float]:
    """Return {ticker: marketCap} from the latest Yahoo profile snapshot."""
    if not _PROFILES_PATH.exists():
        return {}
    df = pd.read_parquet(_PROFILES_PATH, columns=["ticker", "snapshot_date", "marketCap"])
    df = df.dropna(subset=["ticker", "marketCap"])
    if "snapshot_date" in df.columns:
        df = df.sort_values("snapshot_date").drop_duplicates("ticker", keep="last")
    caps = {str(t).upper(): float(c) for t, c in zip(df["ticker"], df["marketCap"]) if c > 0}
    if _PENDING_PROFILES_PATH.exists():
        pending = pd.read_parquet(_PENDING_PROFILES_PATH)
        if {"ticker", "marketCap"}.issubset(pending.columns):
            for ticker, cap in zip(pending["ticker"], pending["marketCap"]):
                if pd.notna(cap) and float(cap) > 0:
                    caps[str(ticker).upper()] = float(cap)
    return caps


def build_graph_payload() -> dict:
    registry = _latest(pd.read_parquet(_REGISTRY_PATH))
    # The theme pipeline's run date: the map describes the market up to this day.
    as_of = (str(pd.Timestamp(registry["date"].max()).date())
             if "date" in registry.columns and registry["date"].notna().any() else None)
    # Two clusters can get the SAME Claude label → duplicate theme names. Collapse
    # to one node per name (keep the highest-confidence row) so the graph doesn't
    # render a disconnected twin floating away from the cluster.
    registry = registry.sort_values("confidence", ascending=False).drop_duplicates("theme_name", keep="first")

    relationships = _latest(pd.read_parquet(_RELATIONSHIPS_PATH))

    valid_themes = set(registry["theme_name"].astype(str))
    ticker_memberships = _membership_from_parquet(valid_themes)
    caps = _market_caps()

    primary_members: dict[str, list[tuple[str, float]]] = {}
    total_count: dict[str, int] = {}
    theme_mcap: dict[str, float] = {}
    published = _published_primary()
    for ticker, pairs in ticker_memberships.items():
        for theme, _score in pairs:
            total_count[theme] = total_count.get(theme, 0) + 1
        primary = published.get(ticker) or (pairs[0] if pairs else None)
        if primary and primary[0] in valid_themes:
            primary_members.setdefault(primary[0], []).append((ticker, primary[1]))
            theme_mcap[primary[0]] = theme_mcap.get(primary[0], 0.0) + caps.get(ticker.upper(), 0.0)

    siblings: dict[str, list[str]] = {}
    for _parent, grp in registry.groupby(registry["parent_theme"].fillna("uncategorized")):
        names = sorted(str(x) for x in grp["theme_name"])
        for n in names:
            siblings[n] = [m for m in names if m != n]

    nodes = []
    node_by_name = {}
    for _, r in registry.iterrows():
        name = str(r["theme_name"])
        prim = sorted(primary_members.get(name, []), key=lambda x: -x[1])
        node = {
                "id": name,
                "label": name,
                "status": "established",
                "parent": str(r.get("parent_theme") or "") or "uncategorized",
                "description": str(r.get("description") or ""),
                "confidence": float(r.get("confidence") or 0.0),
                "related": [x for x in _safe_list(r.get("related_themes")) if x],
                "siblings": siblings.get(name, []),
                "primary_count": len(primary_members.get(name, [])),
                "total_count": total_count.get(name, 0),
                "market_cap": round(theme_mcap.get(name, 0.0)),
                "members": [{"ticker": t, "score": round(s, 3)} for t, s in prim[:_MAX_MEMBERS]],
                "pending_members": [],
                "pending_count": 0,
            }
        nodes.append(node)
        node_by_name[name] = node

    # De-dupe links too (collapsed names can create duplicate edges).
    seen, links = set(), []
    for _, r in relationships.iterrows():
        src, tgt = str(r["source"]), str(r["target"])
        key = (src, tgt, str(r.get("relationship")))
        if src in valid_themes and tgt in valid_themes and src != tgt and key not in seen:
            seen.add(key)
            links.append({"source": src, "target": tgt,
                          "relationship": str(r.get("relationship") or "related"),
                          "strength": float(r.get("strength") or 0.5)})

    def _primary_first(ticker: str, pairs: list[tuple[str, float]]) -> list[tuple[str, float]]:
        primary = published.get(ticker)
        if not primary or primary[0] not in valid_themes:
            return pairs
        return [primary] + [(th, sc) for th, sc in pairs if th != primary[0]]

    ticker_index = {
        t: [{"theme": th, "score": round(sc, 3)} for th, sc in _primary_first(t, pairs)]
        for t, pairs in ticker_memberships.items()
    }

    emerging_count = 0
    if _PENDING_REGISTRY_PATH.exists() and _PENDING_MEMBERSHIP_PATH.exists():
        pending_registry = _latest(pd.read_parquet(_PENDING_REGISTRY_PATH))
        pending_membership = _latest(pd.read_parquet(_PENDING_MEMBERSHIP_PATH))
        pending_by_key = {
            key: group.sort_values("membership_score", ascending=False)
            for key, group in pending_membership.groupby("theme_key")
        }
        for _, row in pending_registry.iterrows():
            theme_type = str(row.get("theme_type") or "")
            theme_name = str(row.get("theme_name") or "")
            members = pending_by_key.get(str(row.get("theme_key")), pd.DataFrame())
            member_rows = [
                {"ticker": str(t), "score": round(float(s), 3)}
                for t, s in zip(members.get("ticker", []), members.get("membership_score", []))
            ]
            if theme_type == "extension" and theme_name in node_by_name:
                node = node_by_name[theme_name]
                node["pending_members"] = member_rows[:_MAX_MEMBERS]
                node["pending_count"] = len(member_rows)
                node["emerging_score"] = float(row.get("emerging_score") or 0.0)
                for member in member_rows:
                    ticker_index.setdefault(member["ticker"], []).append(
                        {"theme": theme_name, "score": member["score"], "status": "pending"}
                    )
                continue
            if theme_type != "provisional":
                continue

            node_id = f"emerging::{theme_name}"
            market_cap = round(sum(caps.get(member["ticker"].upper(), 0.0) for member in member_rows))
            nodes.append(
                {
                    "id": node_id,
                    "label": theme_name,
                    "status": "provisional",
                    "parent": str(row.get("parent_theme") or "emerging_market_theme"),
                    "description": str(row.get("description") or ""),
                    "confidence": float(row.get("emerging_score") or 0.0),
                    "emerging_score": float(row.get("emerging_score") or 0.0),
                    "closest_theme": str(row.get("closest_theme") or ""),
                    "closest_similarity": float(row.get("closest_similarity") or 0.0),
                    "breadth_5d": float(row.get("breadth_5d") or 0.0),
                    "avg_return_5d": float(row.get("avg_return_5d") or 0.0),
                    "volume_acceleration": float(row.get("avg_volume_acceleration") or 0.0),
                    "related": [],
                    "siblings": [],
                    "primary_count": len(member_rows),
                    "total_count": len(member_rows),
                    "pending_count": len(member_rows),
                    "market_cap": market_cap,
                    "members": member_rows[:_MAX_MEMBERS],
                    "pending_members": member_rows[:_MAX_MEMBERS],
                }
            )
            emerging_count += 1
            closest = str(row.get("closest_theme") or "")
            if closest in valid_themes:
                links.append(
                    {
                        "source": node_id,
                        "target": closest,
                        "relationship": "emerging_from",
                        "strength": max(0.35, float(row.get("closest_similarity") or 0.0)),
                    }
                )
            for member in member_rows:
                ticker_index.setdefault(member["ticker"], []).append(
                    {"theme": node_id, "score": member["score"], "status": "provisional"}
                )

    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "as_of": as_of,
        "data_available_at": _published_at(as_of),
        "n_themes": len(nodes),
        "n_links": len(links),
        "n_tickers": len(ticker_index),
        "n_emerging": emerging_count,
        "nodes": nodes,
        "links": links,
        "ticker_index": ticker_index,
    }


def build_html(payload: dict) -> str:
    return _HTML_TEMPLATE.replace("__GRAPH_DATA__", json.dumps(payload, separators=(",", ":")))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    payload = weekly_archive.attach_week(build_graph_payload())
    _HTML_OUT.write_text(build_html(payload), encoding="utf-8")
    archived = weekly_archive.archive_current(payload)
    week = payload.get("week") or {}
    print(
        f"Wrote {_HTML_OUT}\n"
        f"  themes: {payload['n_themes']}  links: {payload['n_links']}  tickers: {payload['n_tickers']}\n"
        f"  week: {week.get('key', 'n/a')}  {week.get('summary') or payload.get('week_error', '')}\n"
        f"  archived: {archived or 'no (week summary failed)'}\n"
        f"  open it directly in a browser (no server needed; past weeks need the published site)."
    )


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Theme Explorer — 3D</title>
<style>
  /* light theme (default vars) — body.dark overrides for dark mode */
  :root { --bg:#eef2f8; --panel:rgba(255,255,255,.96); --panel2:#f4f7fc; --line:#d2dbe8;
          --txt:#1c2740; --dim:#64708a; --accent:#2563eb; --hover:#eaf0fb; --chip:#eef3fb;
          --chiptext:#3a465e; --rowborder:#e7edf6; --connbg:#eaeff8; --connhover:#e0e8f5;
          --desc:#3a465e; --overlay:rgba(255,255,255,.92); --kbd:#e8eef8; --selrow:#dde9fc;
          --up:#15803d; --down:#c2410c;
          --bggrad:radial-gradient(ellipse at 30% 15%, #ffffff 0%, #e9eef7 55%, #dde5f1 100%); }
  body.dark { --bg:#070b14; --panel:rgba(13,18,30,.93); --panel2:#0e1320; --line:#23314c;
          --txt:#dce5f5; --dim:#8a97b4; --accent:#5db0ff; --hover:#16223a; --chip:#15203a;
          --chiptext:#bcc9e2; --rowborder:#141d2c; --connbg:#121b2c; --connhover:#1b273e;
          --desc:#c5d1e6; --overlay:rgba(10,15,26,.85); --kbd:#1b2740; --selrow:#1d2c49;
          --up:#4ade80; --down:#fb923c;
          --bggrad:radial-gradient(ellipse at 30% 20%, #0d1530 0%, #070a14 50%, #03040a 100%); }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; background:var(--bg); color:var(--txt); overflow:hidden;
      font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; background:var(--bggrad); }
  #graph { position:absolute; inset:0 560px 0 0; }
  #side { position:absolute; top:0; right:0; bottom:0; width:560px; background:var(--panel);
      backdrop-filter:blur(8px); border-left:1px solid var(--line); display:flex; flex-direction:column; }
  #side header { padding:14px 16px 12px; border-bottom:1px solid var(--line); }
  .hrow { display:flex; align-items:center; justify-content:space-between; gap:10px; }
  .hbtns { display:flex; gap:8px; }
  #side header h1 { margin:0; font-size:15px; letter-spacing:.4px; }
  .btn { background:var(--chip); border:1px solid var(--line); color:var(--txt); font-size:12px;
      padding:6px 12px; border-radius:7px; cursor:pointer; white-space:nowrap; }
  .btn:hover:not(:disabled) { border-color:var(--accent); color:var(--accent); }
  .btn:disabled { opacity:.4; cursor:default; }
  .wkrow { margin-top:10px; justify-content:flex-start; gap:6px; }
  .wkrow .btn { padding:6px 10px; }
  #weeksel { flex:1; min-width:0; padding:6px 8px; background:var(--panel2); border:1px solid var(--line);
      border-radius:7px; color:var(--txt); font-size:12.5px; }
  #weeksel:focus { outline:none; border-color:var(--accent); }
  .ctrlrow { margin-top:8px; justify-content:flex-start; gap:12px; }
  .slider { display:flex; align-items:center; gap:8px; font-size:12px; color:var(--dim); flex:1; }
  .slider input { flex:1; accent-color:var(--accent); }
  .slider input:disabled { opacity:.4; }
  .slider .val { min-width:64px; color:var(--txt); font-variant-numeric:tabular-nums; }
  #week { display:none; border-bottom:1px solid var(--line); background:color-mix(in srgb, var(--accent) 5%, transparent); }
  #week.show { display:block; }
  .wkhdr { display:flex; justify-content:space-between; align-items:center; padding:9px 16px; cursor:pointer;
      font-size:10.5px; text-transform:uppercase; letter-spacing:.6px; color:var(--accent); }
  .wkhdr:hover { background:var(--hover); }
  .wkhdr .tg { color:var(--dim); text-transform:none; letter-spacing:0; }
  .wkbody { padding:0 16px 12px; max-height:36vh; overflow-y:auto; }
  #week.closed .wkbody { display:none; }
  .wksum { font-size:12.5px; line-height:1.55; color:var(--desc); }
  .wkstats { font-size:11px; color:var(--dim); margin-top:6px; }
  .wknote { font-size:10.5px; color:var(--dim); margin-top:10px; line-height:1.5; }
  .wknews { font-size:12px; line-height:1.45; margin:4px 0; }
  .wknews a { color:var(--txt); text-decoration:none; } .wknews a:hover { color:var(--accent); text-decoration:underline; }
  .wknews .when { color:var(--dim); font-size:10.5px; }
  .up { color:var(--up); } .down { color:var(--down); }
  #pins { display:none; border-bottom:1px solid var(--line); background:color-mix(in srgb, var(--accent) 6%, transparent); max-height:32%; overflow-y:auto; }
  #pins.show { display:block; }
  .pinhdr { font-size:10.5px; text-transform:uppercase; letter-spacing:.6px; color:var(--accent); padding:10px 16px 5px; display:flex; justify-content:space-between; }
  .pinhdr .none { color:var(--dim); cursor:pointer; text-transform:none; letter-spacing:0; }
  .pinhdr .none:hover { color:var(--accent); }
  .pinrow { display:flex; align-items:center; gap:9px; padding:5px 16px; font-size:12.5px; }
  .pinrow:hover { background:var(--hover); }
  .pinrow.off { opacity:.5; }
  .pinrow .box { display:inline-flex; width:15px; height:15px; border:1px solid var(--accent); border-radius:4px; align-items:center; justify-content:center; font-size:10px; color:var(--bg); cursor:pointer; }
  .pinrow.on .box { background:var(--accent); }
  .pinrow .pn { flex:1; cursor:pointer; } .pinrow .pn:hover { color:var(--accent); }
  .pinrow .ct { color:var(--dim); font-size:10px; }
  .pinrow .rm { color:var(--dim); cursor:pointer; padding:0 3px; } .pinrow .rm:hover { color:#e0455e; }
  #side header .meta { color:var(--dim); font-size:11px; margin-top:4px; }
  #search { width:100%; margin-top:10px; padding:9px 11px; background:var(--panel2); border:1px solid var(--line); border-radius:8px; color:var(--txt); font-size:13px; }
  #search:focus { outline:none; border-color:var(--accent); }
  #tickercard { display:none; padding:11px 16px; border-bottom:1px solid var(--line); background:color-mix(in srgb, var(--accent) 8%, transparent); }
  #tickercard.show { display:block; }
  #tickercard h3 { margin:0 0 6px; font-size:13px; } #tickercard h3 b { color:var(--accent); }
  #list { flex:1; overflow-y:auto; }
  .row { padding:9px 16px; border-bottom:1px solid var(--rowborder); cursor:pointer; font-size:13px; }
  .row:hover { background:var(--hover); }
  .row.sel { background:var(--selrow); box-shadow:inset 3px 0 0 var(--accent); }
  .row .nm { color:var(--txt); }
  .row .ct { color:var(--dim); font-size:11px; float:right; }
  .row .pt { color:var(--dim); font-size:11px; display:block; margin-top:2px; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px; vertical-align:middle; box-shadow:0 0 0 1px rgba(0,0,0,.18); }
  #detail { border-top:1px solid var(--line); max-height:58%; overflow-y:auto; padding:0 16px 18px; display:none; background:var(--panel2); }
  #detail.show { display:block; }
  #detail h2 { font-size:14px; margin:14px 0 4px; word-break:break-word; }
  #detail .sub { color:var(--dim); font-size:11px; margin-bottom:8px; }
  #detail .desc { font-size:12px; line-height:1.55; color:var(--desc); margin-bottom:10px; }
  .sec { font-size:10.5px; text-transform:uppercase; letter-spacing:.7px; color:var(--accent); margin:13px 0 6px; }
  .wkbody .sec { margin:10px 0 5px; }
  .conn { font-size:12px; padding:5px 8px; margin-bottom:4px; border-radius:6px; cursor:pointer; background:var(--connbg); display:flex; justify-content:space-between; gap:8px; align-items:center; }
  .conn:hover { background:var(--connhover); }
  .conn .rel { color:var(--dim); font-size:10px; white-space:nowrap; }
  .chips { display:flex; flex-wrap:wrap; gap:5px; }
  .chip { font-size:11px; padding:3px 8px; background:var(--chip); border:1px solid var(--line); border-radius:11px; color:var(--chiptext); cursor:pointer; }
  .chip:hover { border-color:var(--accent); color:var(--accent); }
  .chip.off { cursor:default; opacity:.6; text-decoration:line-through; }
  .chip.off:hover { border-color:var(--line); color:var(--chiptext); }
  .chip .sc { color:var(--dim); margin-left:5px; }
  #legend, #help { position:absolute; left:14px; background:var(--overlay); border:1px solid var(--line); border-radius:9px; padding:10px 13px; font-size:11px; box-shadow:0 2px 12px rgba(20,30,60,.18); }
  #legend { bottom:14px; } #help { top:14px; color:var(--dim); max-width:380px; line-height:1.7; }
  #help b { color:var(--txt); }
  #legend b { display:block; margin-bottom:6px; color:var(--dim); text-transform:uppercase; letter-spacing:.5px; }
  #legend .li { display:flex; align-items:center; gap:8px; margin:3px 0; }
  #legend .sw { width:20px; height:3px; border-radius:2px; }
  #legend .hd2 { margin-top:9px; }
  #legend .colrow { display:flex; align-items:center; gap:12px; margin:4px 0; color:var(--txt); }
  #legend label { display:flex; align-items:center; gap:5px; cursor:pointer; }
  #legend input[type=checkbox] { accent-color:var(--accent); margin:0; cursor:pointer; }
  #legend input[type=checkbox]:disabled + span { opacity:.45; }
  #legend input[type=color] { width:26px; height:18px; padding:0; border:1px solid var(--line); border-radius:4px; background:none; cursor:pointer; }
  #legend .lnk { color:var(--dim); cursor:pointer; text-decoration:underline; }
  #legend .lnk:hover { color:var(--accent); }
  #legend .gbar { width:190px; height:8px; border-radius:4px; margin:6px 0 2px; }
  #legend .gscale { width:190px; display:flex; justify-content:space-between; color:var(--dim); font-variant-numeric:tabular-nums; }
  #legend .note { color:var(--dim); max-width:260px; line-height:1.45; margin:4px 0 0; }
  .dot.hollow { background:transparent !important; box-shadow:inset 0 0 0 2px var(--dim); }
  kbd { background:var(--kbd); border:1px solid var(--line); border-radius:4px; padding:1px 5px; font-size:10px; color:var(--txt); }
</style>
</head>
<body class="dark">
<div id="graph"></div>
<div id="help">
  <b>Fly:</b> <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> move ·
  <kbd>Space</kbd> up · <kbd>Shift</kbd> down · <kbd>Q</kbd>/<kbd>E</kbd> roll · drag = look · scroll = zoom<br/>
  <b>Click</b> a node/row/connection to pin &amp; highlight. Hover anything to preview. Click a ticker to jump to its themes.<br/>
  <b>Family spacing</b> pulls outlying family clouds toward the core · <b>◀ ▶</b> step through past weeks.<br/>
  <b>Colours</b> show each theme's move over the week; switch them off or pick new ones in the legend.
</div>
<div id="legend">
  <b>Node colour</b>
  <label class="colrow" title="Off: each theme takes its parent family's colour"><input type="checkbox" id="perfmode" /><span>Colour by week move</span></label>
  <div id="perfctl">
    <div class="colrow">
      <label title="Colour for themes whose names rose"><input type="color" id="colpos" /> up</label>
      <label title="Colour for themes whose names fell"><input type="color" id="colneg" /> down</label>
      <span class="lnk" id="colreset" title="Back to green / red">reset</span>
    </div>
    <div class="gbar" id="gbar"></div>
    <div class="gscale"><span id="gneg"></span><span>0%</span><span id="gpos"></span></div>
  </div>
  <div class="note" id="colnote"></div>
  <b class="hd2">Relationship</b>
  <div id="rellegend"></div>
</div>
<div id="side">
  <header>
    <div class="hrow"><h1>Theme Explorer</h1>
      <div class="hbtns"><button id="emergingbtn" class="btn">Emerging: on</button><button id="themebtn" class="btn">☀ Light</button><button id="reset" class="btn" title="Clear selections and reset camera">⌂ Reset view</button></div>
    </div>
    <div class="meta" id="meta"></div>
    <div class="hrow wkrow" id="wkrow">
      <button id="wkprev" class="btn" title="Previous week">◀</button>
      <select id="weeksel" title="Show the theme map of another week"></select>
      <button id="wknext" class="btn" title="Next week">▶</button>
    </div>
    <div class="hrow ctrlrow">
      <button id="cloudbtn" class="btn" title="Show a cloud around each parent family">☁ Clouds: on</button>
      <label class="slider" title="How far outlying family clouds sit from the core of the map, as a share of the gap the layout produced. The layout inside each family is kept.">Family spacing
        <input id="spacing" type="range" min="0" max="100" step="1" value="15" disabled />
        <span class="val" id="spacingval">settling…</span></label>
    </div>
    <input id="search" placeholder="Search a theme or a ticker (e.g. AAPL)…" autocomplete="off" spellcheck="false" />
  </header>
  <div id="week"></div>
  <div id="pins"></div>
  <div id="tickercard"></div>
  <div id="list"></div>
  <div id="detail"></div>
</div>

<script src="https://unpkg.com/three@0.160.0/build/three.min.js"></script>
<script src="https://unpkg.com/3d-force-graph@1.73.4/dist/3d-force-graph.min.js"></script>
<script>
const DATA = __GRAPH_DATA__;
const REL_COLORS = { correlated:'#6f7dff', supply_chain:'#28c08a', drives_demand:'#ff9e2c',
                     enables:'#ff6fb0', competes_with:'#ff5d5d', emerging_from:'#ffd166', related:'#8aa0c0' };
// Each parent family is held together (pull) and families are kept from overlapping
// (push), so every family reads as one cloud. Links still decide which families sit
// side by side and the layout inside each family.
const FAMILY_PULL = 0.5, FAMILY_PUSH = 0.5;
const WEEK_KEY_RE = /^\d{4}-W\d{2}$/;
const LAYOUT_TICKS = 320;
// names only on the largest families (older weeks have ~50 small ones)
const LABEL_MIN_THEMES = 3, LABEL_MAX = 14;
function hexA(hex,a){ const m=hex.replace('#',''); const r=parseInt(m.substr(0,2),16),
  g=parseInt(m.substr(2,2),16), b=parseInt(m.substr(4,2),16); return `rgba(${r},${g},${b},${a})`; }
function esc(s){ return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function pretty(id){ const s = String(id).replace(/^emerging::/,'').replace(/_/g,' ').trim(); return s.charAt(0).toUpperCase() + s.slice(1); }
function fmtPct(v){ return v==null ? 'n/a' : (v>=0?'+':'') + (v*100).toFixed(1) + '%'; }
function pctClass(v){ return v==null ? '' : v>=0 ? 'up' : 'down'; }
function fmtDay(iso){ const d = new Date(iso + 'T12:00:00'); return isNaN(d) ? String(iso) : d.toLocaleDateString('en-US', { month:'short', day:'numeric', year:'numeric' }); }

// ---------- week state (the map on screen) ----------
let D = null, byId = {}, maxMcap = 1;
function parentColor(p){ let h=0; for(let i=0;i<p.length;i++) h=(h*31+p.charCodeAt(i))>>>0;
  return `hsl(${h%360}, ${62+(h>>3)%22}%, ${55+(h>>6)%10}%)`; }
// fresh copy per load: the force engine mutates nodes and links in place
function prepare(src){
  const d = structuredClone(src); byId = {};
  d.nodes.forEach(n => { n.neighbors = []; n.linksByOther = {}; byId[n.id] = n; });
  d.links.forEach(l => {
    const s = byId[l.source], t = byId[l.target]; if (!s || !t) return;
    if (!s.linksByOther[t.id]) s.neighbors.push(t);
    if (!t.linksByOther[s.id]) t.neighbors.push(s);
    (s.linksByOther[t.id] = s.linksByOther[t.id] || []).push({ ...l, dir:'out' });
    (t.linksByOther[s.id] = t.linksByOther[s.id] || []).push({ ...l, dir:'in' });
  });
  const moves = (d.week && d.week.theme_moves) || {};
  d.nodes.forEach(n => {
    n.famColor = n.status==='provisional' ? '#ffd166' : parentColor(n.parent);
    const m = moves[n.id];                       // [median move, share up, priced names]
    n.move = m ? m[0] : null; n.breadth = m ? m[1] : null; n.nPriced = m ? m[2] : 0;
    n.color = n.famColor;
  });
  return d;
}
const themesOf = tk => (D.ticker_index[tk] || []).map(x => x.theme);
const nodeSize = n => n.status==='provisional'
  ? 6 + 8 * Math.max(0.15, n.emerging_score || 0)
  : 3.2 + 16 * Math.sqrt((n.market_cap || 0) / maxMcap);
function fmtCap(v){ v = v || 0;
  if (v >= 1e12) return '$' + (v/1e12).toFixed(2) + 'T';
  if (v >= 1e9)  return '$' + (v/1e9).toFixed(1) + 'B';
  if (v >= 1e6)  return '$' + (v/1e6).toFixed(0) + 'M';
  return v ? '$' + v.toFixed(0) : 'n/a'; }

// ---------- node colours: the week's move (default) or the parent family ----------
// move = median 5-session return of the theme's names (theme_moves in the week summary).
// Up/down colours are the viewer's own choice, remembered in this browser.
const COLOR_PREFS_KEY = 'themeExplorer.nodeColors';
const DEFAULT_COLORS = { mode:'perf', pos:'#22c55e', neg:'#ef4444' };
const MIN_PRICED = 3;                  // fewer priced names: hollow orb, no colour claimed
const NEUTRAL = { dark:'#8d97a8', light:'#a3acb9' }, NODATA = { dark:'#7d879a', light:'#8e97a6' };
const HEX_RE = /^#[0-9a-f]{6}$/i;
function loadColorPrefs(){
  try {
    const p = JSON.parse(localStorage.getItem(COLOR_PREFS_KEY) || '{}') || {};
    return { mode: p.mode === 'family' ? 'family' : 'perf',
             pos: HEX_RE.test(p.pos) ? p.pos : DEFAULT_COLORS.pos, neg: HEX_RE.test(p.neg) ? p.neg : DEFAULT_COLORS.neg };
  } catch (e) { return { ...DEFAULT_COLORS }; }   // storage blocked (private mode, file://)
}
const colors = loadColorPrefs();
function saveColorPrefs(){ try { localStorage.setItem(COLOR_PREFS_KEY, JSON.stringify(colors)); } catch (e) {} }
let perfScale = 0.02;
const hasMoves = () => !!(D && D.week && D.week.theme_moves);
const perfOn = () => colors.mode === 'perf' && hasMoves();
const priced = n => n.move != null && n.nPriced >= MIN_PRICED;
// full colour at the week's 90th-percentile absolute move (whole percent, at least 2%)
function setPerfScale(){
  const a = D.nodes.filter(priced).map(n => Math.abs(n.move)).sort((x, y) => x - y);
  perfScale = Math.max(0.02, Math.ceil((a.length ? a[Math.floor(0.9 * (a.length - 1))] : 0) * 100) / 100);
}
const _ca = new THREE.Color(), _cb = new THREE.Color();
function moveColor(m){
  if (!m) return NEUTRAL[theme];
  // a floor of 20% so even a small move shows its sign; square root spreads the small ones
  const t = 0.2 + 0.8 * Math.sqrt(Math.min(1, Math.abs(m) / perfScale));
  return '#' + _ca.set(NEUTRAL[theme]).lerp(_cb.set(m > 0 ? colors.pos : colors.neg), t).getHexString();
}
const nodeColor = n => !perfOn() ? n.famColor : priced(n) ? moveColor(n.move) : NODATA[theme];
function moveText(n){
  if (!hasMoves()) return '';
  if (n.move == null) return 'week move: no priced names';
  if (n.nPriced < MIN_PRICED) return `week ${fmtPct(n.move)} · only ${n.nPriced} priced name${n.nPriced > 1 ? 's' : ''}, not coloured`;
  return `week ${fmtPct(n.move)} · median of ${n.nPriced} names · ${Math.round(n.breadth * 100)}% up`;
}
const dotHtml = n => `<span class="dot${n.__hollow ? ' hollow' : ''}" data-dot="${esc(n.id)}" style="background:${n.color}"></span>`;
function applyColors(){
  if (!D) return;
  D.nodes.forEach(n => {
    n.color = nodeColor(n); n.__hollow = perfOn() && !priced(n);
    const o = n.__obj; if (!o) return;
    const tex = orbTexture(n.__hollow);
    if (o.__mat.map !== tex) { o.__mat.map = tex; o.__mat.needsUpdate = true; }
    o.__mat.color.set(n.color);
  });
  document.querySelectorAll('.dot[data-dot]').forEach(el => { const n = byId[el.dataset.dot]; if (!n) return;
    el.style.background = n.color; el.classList.toggle('hollow', !!n.__hollow); });
  renderLegend();
}
const elPerf = document.getElementById('perfmode'), elPerfCtl = document.getElementById('perfctl'),
      elPos = document.getElementById('colpos'), elNeg = document.getElementById('colneg');
const pctWhole = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.round(Math.abs(v) * 100) + '%';
function renderLegend(){
  const ok = hasMoves(), on = perfOn();
  elPerf.checked = on; elPerf.disabled = !ok;
  elPerfCtl.style.display = on ? '' : 'none';
  if (elPos.value !== colors.pos) elPos.value = colors.pos;
  if (elNeg.value !== colors.neg) elNeg.value = colors.neg;
  if (on) {
    const stops = []; for (let i = 0; i <= 20; i++) stops.push(`${moveColor(perfScale * (i / 10 - 1))} ${i * 5}%`);
    document.getElementById('gbar').style.background = `linear-gradient(90deg, ${stops.join(', ')})`;
    document.getElementById('gneg').textContent = pctWhole(-perfScale);
    document.getElementById('gpos').textContent = pctWhole(perfScale);
  }
  document.getElementById('colnote').textContent = !ok
    ? 'No price data for this week: family colours.'
    : on ? `Median move of each theme's names over the week. Hollow = under ${MIN_PRICED} priced names.`
         : 'Colour = parent family.';
}
elPerf.onchange = () => { colors.mode = elPerf.checked ? 'perf' : 'family'; saveColorPrefs(); applyColors(); };
elPos.oninput = () => { colors.pos = elPos.value; applyColors(); };
elNeg.oninput = () => { colors.neg = elNeg.value; applyColors(); };
elPos.onchange = elNeg.onchange = saveColorPrefs;
document.getElementById('colreset').onclick = () => {
  colors.pos = DEFAULT_COLORS.pos; colors.neg = DEFAULT_COLORS.neg; saveColorPrefs(); applyColors(); };

// ---------- orb sprites: white, tinted per node by its material colour ----------
// solid = disc + ring (the tint darkens the grey ring into an edge on light and dark);
// hollow = ring only, for themes with too few priced names to colour
const _orb = {};
function orbTexture(hollow){
  const key = hollow ? 'hollow' : 'solid'; if (_orb[key]) return _orb[key];
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d');
  if (hollow) { g.fillStyle = 'rgba(255,255,255,0.12)'; g.beginPath(); g.arc(64,64,49,0,Math.PI*2); g.fill(); }
  else {
    const grd = g.createRadialGradient(64,64,4, 64,64,52);
    grd.addColorStop(0.0, '#ffffff'); grd.addColorStop(0.78, '#ffffff'); grd.addColorStop(1.0, 'rgba(255,255,255,0)');
    g.fillStyle = grd; g.beginPath(); g.arc(64,64,52,0,Math.PI*2); g.fill();
  }
  g.lineWidth = hollow ? 10 : 6; g.strokeStyle = hollow ? 'rgba(255,255,255,0.95)' : 'rgba(150,150,150,0.8)';
  g.beginPath(); g.arc(64,64,49,0,Math.PI*2); g.stroke();
  return (_orb[key] = new THREE.CanvasTexture(c));
}
function makeNode(n){
  const mat = new THREE.SpriteMaterial({ map: orbTexture(n.__hollow), color: new THREE.Color(n.color), transparent:true,
      blending: THREE.NormalBlending, depthWrite:false, opacity:0.96 });
  const s = new THREE.Sprite(mat);
  const base = nodeSize(n) * 2.2; s.scale.set(base, base, 1); s.renderOrder = 2;
  s.__base = base; s.__mat = mat; n.__obj = s; return s;
}

// ---------- graph ----------
const elGraph = document.getElementById('graph');
let selected = null, hovered = null, tickerSet = null, previewSet = null;
let showEmerging = true;
const pins = [], enabled = new Set();
const nodeShown = n => showEmerging || n.status!=='provisional';

function families(nodes, pos){
  const fam = {};
  for (const n of nodes){ const p = pos(n), f = fam[n.parent] || (fam[n.parent] = { id:n.parent, x:0, y:0, z:0, n:0, r:0, list:[] });
    f.x += p.x; f.y += p.y; f.z += p.z; f.n++; f.list.push(n); }
  const F = Object.values(fam);
  for (const f of F){ f.x /= f.n; f.y /= f.n; f.z /= f.n; let s = 0;
    for (const n of f.list){ const p = pos(n), dx = p.x-f.x, dy = p.y-f.y, dz = p.z-f.z; s += dx*dx+dy*dy+dz*dz; }
    f.r = Math.sqrt(s / f.n); }
  return F;
}
const livePos = n => ({ x:n.x, y:n.y, z:n.z||0 });
function familyForce(pull, push){
  let nodes = [];
  function force(alpha){
    const F = families(nodes, livePos);
    F.forEach(f => { f.r += 24; f.vx = f.vy = f.vz = 0; });
    for (let i = 0; i < F.length; i++) for (let j = i+1; j < F.length; j++){
      const a = F[i], b = F[j]; let dx = b.x-a.x, dy = b.y-a.y, dz = b.z-a.z;
      const d = Math.sqrt(dx*dx+dy*dy+dz*dz) || 1e-6, overlap = a.r + b.r - d;
      if (overlap <= 0) continue;
      const k = push * alpha * overlap / d, wa = b.n/(a.n+b.n), wb = a.n/(a.n+b.n);  // the smaller family yields
      dx *= k; dy *= k; dz *= k;
      a.vx -= dx*wa; a.vy -= dy*wa; a.vz -= dz*wa; b.vx += dx*wb; b.vy += dy*wb; b.vz += dz*wb;
    }
    const k = pull * alpha;
    F.forEach(f => f.list.forEach(n => {
      n.vx += (f.x-n.x)*k + f.vx; n.vy += (f.y-n.y)*k + f.vy; n.vz += (f.z-(n.z||0))*k + f.vz; }));
  }
  force.initialize = ns => { nodes = ns; };
  return force;
}

const Graph = ForceGraph3D()(elGraph)
  .showNavInfo(false)
  .nodeThreeObject(makeNode)
  .nodeVisibility(nodeShown)
  .linkVisibility(l => showEmerging || !String(endpoints(l)[0]).startsWith('emerging::'))
  .nodeLabel(n => `<div style="font:13px sans-serif;color:#fff;padding:5px 8px;
      background:rgba(8,12,20,.95);border:1px solid #2a3650;border-radius:7px">
      <b>${esc(n.label||n.id)}${n.status==='provisional'?' · EMERGING':''}</b><br><span style="color:#8a98b3">${esc(n.parent)} · ${fmtCap(n.market_cap)} · ${n.primary_count} tickers · ${n.neighbors.length} links</span>${hasMoves() ? `<br><span style="color:${priced(n) ? (n.move >= 0 ? '#4ade80' : '#fb923c') : '#8a98b3'}">${esc(moveText(n))}</span>` : ''}</div>`)
  .linkColor(colorLink)
  .linkWidth(l => isActive(l) ? 2.6 : 1.0)
  .linkOpacity(0.9)
  .linkDirectionalParticles(l => isActive(l) ? 4 : 0)
  .linkDirectionalParticleWidth(2.4)
  .linkDirectionalParticleSpeed(0.006)
  .onNodeClick(n => pinTheme(n.id, true))
  .onNodeHover(n => { hovered = n; elGraph.style.cursor = n ? 'pointer' : 'grab'; refresh(); });

Graph.d3Force('charge').strength(-230);
Graph.d3Force('link').distance(l => 36 + 46 * (1 - (l.strength || 0.5)));
Graph.d3Force('family', familyForce(FAMILY_PULL, FAMILY_PUSH));
// size the canvas to its panel (it defaults to the whole window, which centred the map behind the sidebar)
Graph.width(elGraph.clientWidth).height(elGraph.clientHeight);

function hlSet(){ return previewSet || tickerSet || enabled; }
function endpoints(l){ return [ typeof l.source==='object'?l.source.id:l.source,
                                typeof l.target==='object'?l.target.id:l.target ]; }
function isActive(l){
  const [s,t] = endpoints(l);
  if (previewSet || tickerSet) { const S = previewSet||tickerSet; return S.has(s) && S.has(t); }
  if (enabled.size && (enabled.has(s) || enabled.has(t))) return true;
  if (hovered && (s===hovered.id || t===hovered.id)) return true;
  return false;
}
function colorLink(l){ const base = REL_COLORS[l.relationship]||REL_COLORS.related;
  return isActive(l) ? base : hexA(base, 0.34); }

function refresh(){
  if (!D) return;
  const HL = hlSet(), hov = hovered ? hovered.id : null, any = HL.size > 0 || hov;
  D.nodes.forEach(n => {
    const o = n.__obj; if (!o) return;
    let st = 'normal';
    if (any) {
      const active = HL.has(n.id) || n.id === hov;
      let neigh = false;
      if (!active) {
        if (hov && byId[hov] && byId[hov].linksByOther[n.id]) neigh = true;
        if (!neigh) for (const id of HL) { if (byId[id] && byId[id].linksByOther[n.id]) { neigh = true; break; } }
      }
      st = active ? 'active' : neigh ? 'neighbor' : 'dim';
    }
    n.__state = st;
    const m = o.__mat;
    if (st==='active'){ m.opacity = 1.0; o.__mul = 1.55; }
    else if (st==='neighbor'){ m.opacity = 0.96; o.__mul = 1.15; }
    else if (st==='dim'){ m.opacity = 0.34; o.__mul = 0.9; }
    else { m.opacity = 0.96; o.__mul = 1.0; }
  });
  dimClouds(any);
  Graph.linkColor(colorLink).linkWidth(l => isActive(l)?2.6:1.0).linkDirectionalParticles(l => isActive(l)?4:0);
}

// ---------- family clouds ----------
const cloudRoot = new THREE.Group(); Graph.scene().add(cloudRoot);
let clouds = [], showClouds = true;
const CLOUD_STYLE = { dark: { blending: THREE.NormalBlending, opacity: 0.085, label: 0.9 },
                      light: { blending: THREE.NormalBlending, opacity: 0.09, label: 0.95 } };
let _cloudTex = null;
function cloudTexture(){
  if (_cloudTex) return _cloudTex;
  const c = document.createElement('canvas'); c.width = c.height = 256;
  const g = c.getContext('2d'); let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 22; i++){
    const a = rnd()*Math.PI*2, d = rnd()*40, x = 128+Math.cos(a)*d, y = 128+Math.sin(a)*d, r = 42+rnd()*44;
    const grd = g.createRadialGradient(x,y,0,x,y,r);
    grd.addColorStop(0, 'rgba(255,255,255,0.26)'); grd.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = grd; g.fillRect(0,0,256,256);
  }
  return (_cloudTex = new THREE.CanvasTexture(c));
}
function textSprite(text, color){
  const c = document.createElement('canvas'), g = c.getContext('2d'), fs = 44;
  const font = `600 ${fs}px -apple-system,Segoe UI,Roboto,sans-serif`;
  g.font = font; c.width = Math.ceil(g.measureText(text).width) + 28; c.height = fs + 22;
  g.font = font; g.textBaseline = 'middle'; g.lineJoin = 'round';
  g.lineWidth = 7; g.strokeStyle = theme==='dark' ? 'rgba(3,6,14,0.8)' : 'rgba(255,255,255,0.9)';
  // light mode: the same hue, darkened, so pale family colours stay readable
  const fill = theme==='dark' ? color : color.startsWith('hsl(') ? color.replace(/,\s*\d+%\)$/, ', 30%)') : '#8a5a00';
  g.strokeText(text, 14, c.height/2); g.fillStyle = fill; g.fillText(text, 14, c.height/2);
  const tex = new THREE.CanvasTexture(c); tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent:true, depthWrite:false });
  const s = new THREE.Sprite(mat); s.__aspect = c.width / c.height; s.renderOrder = 3;
  s.__mat = mat; return s;
}
function disposeClouds(){
  cloudRoot.children.slice().forEach(o => { cloudRoot.remove(o); if (o.material){ if (o.material.map && o.material.map !== _cloudTex) o.material.map.dispose(); o.material.dispose(); } });
  clouds = [];
}
// one cloud per parent family: a body at its centre, a puff on every member and one
// between linked members, with the family name at the centre. Sizes follow the layout
// every frame (see updateClouds), so clouds stay continuous however spread the map is.
function buildClouds(){
  disposeClouds(); if (!D) return;
  const style = CLOUD_STYLE[theme], tex = cloudTexture(), fams = {};
  D.nodes.forEach(n => (fams[n.parent] = fams[n.parent] || []).push(n));
  const maxN = Math.max(1, ...Object.values(fams).map(a => a.length));
  const named = new Set(Object.entries(fams).filter(([, a]) => a.length >= LABEL_MIN_THEMES)
    .sort((a, b) => b[1].length - a[1].length).slice(0, LABEL_MAX).map(([p]) => p));
  Object.entries(fams).forEach(([parent, ns]) => {
    const color = ns.every(n => n.status==='provisional') ? '#ffd166' : parentColor(parent);
    const ids = new Set(ns.map(n => n.id)), puffs = [];
    const mkPuff = (a, b, w) => {
      const mat = new THREE.SpriteMaterial({ map: tex, color: new THREE.Color(color), transparent:true,
        opacity: style.opacity * w, blending: style.blending, depthWrite:false });
      const s = new THREE.Sprite(mat); s.renderOrder = 1; s.visible = false; cloudRoot.add(s);
      puffs.push({ s, a, b, w });
    };
    if (ns.length >= 3) mkPuff(null, null, 0.6);            // body
    ns.forEach(n => mkPuff(n, null, 1));
    D.links.forEach(l => { const [x, y] = endpoints(l);
      if (ids.has(x) && ids.has(y)) mkPuff(byId[x], byId[y], 0.8); });
    const label = named.has(parent) ? textSprite(pretty(parent), color) : null;
    if (label) { label.visible = false; cloudRoot.add(label); }
    clouds.push({ parent, ns, puffs, label, style, weight: Math.sqrt(ns.length / maxN) });
  });
  dimClouds(false);
}
function dimClouds(any){
  clouds.forEach(c => {
    const hot = !any || c.ns.some(n => n.__state==='active' || n.__state==='neighbor');
    const k = hot ? 1 : 0.35;
    c.puffs.forEach(p => { p.s.material.opacity = c.style.opacity * p.w * k; });
    c.labelK = c.style.label * (hot ? 1 : 0.4);
  });
}
const placed = n => n.x !== undefined && nodeShown(n);
function updateClouds(){
  cloudRoot.visible = showClouds;
  if (!showClouds || !D) return;
  // the map's overall spread sets label size; each family's own spread sets its puffs
  const all = D.nodes.filter(placed); if (!all.length) return;
  const F = families(all, livePos), byFam = {}; F.forEach(f => { byFam[f.id] = f; });
  const pxToWorld = 2 * Math.tan(cam.fov * Math.PI / 360) / Math.max(1, elGraph.clientHeight), farRef = 0.75 * defaultCameraDistance();
  clouds.forEach(c => {
    const f = byFam[c.parent];
    if (c.label) c.label.visible = !!f;
    if (!f) { c.puffs.forEach(p => { p.s.visible = false; }); return; }
    const base = Math.max(90, Math.min(260, 0.9 * f.r));
    c.puffs.forEach(p => {
      const a = p.a, b = p.b;
      if (!a) { p.s.visible = true; p.s.position.set(f.x, f.y, f.z); const z = Math.max(base, 1.9 * f.r); p.s.scale.set(z, z, 1); return; }
      const ok = placed(a) && (!b || placed(b));
      p.s.visible = ok; if (!ok) return;
      if (b) p.s.position.set((a.x+b.x)/2, (a.y+b.y)/2, ((a.z||0)+(b.z||0))/2);
      else p.s.position.set(a.x, a.y, a.z||0);
      const z = b ? base * 0.85 : base + nodeSize(a) * 3; p.s.scale.set(z, z, 1);
    });
    if (!c.label) return;
    const L = labelPx(c, f, farRef);
    c.label.visible = L.px > 0; if (!L.px) return;
    const h = L.px * pxToWorld * L.d;
    c.label.position.set(f.x, f.y, f.z); c.label.scale.set(h * c.label.__aspect, h, 1);
    c.label.__mat.opacity = (c.labelK ?? c.style.label) * L.fade;
  });
}
// Family names are sized in screen pixels: full size from about the default view out,
// shrinking as the camera closes in on the family, fading out and hidden once the camera
// is next to or inside its cloud, so the name never sits in front of what you flew to.
const _lv = new THREE.Vector3();
function labelPx(c, f, farRef){
  const d = cam.position.distanceTo(_lv.set(f.x, f.y, f.z));
  const near = 1.5 * f.r + 150, far = Math.max(2.5 * near, farRef);
  const s = Math.max(0, Math.min(1, (d - near) / (far - near)));
  if (s <= 0) return { d, px: 0, fade: 0 };
  let px = (18 + 12 * c.weight) * (0.45 + 0.55 * s);
  if (d > 1.6 * far) px *= Math.max(0.6, 1.6 * far / d);     // zoomed far out: ease off a little
  return { d, px, fade: Math.min(1, s / 0.15) };
}
document.getElementById('cloudbtn').onclick = () => {
  showClouds = !showClouds;
  document.getElementById('cloudbtn').textContent = `☁ Clouds: ${showClouds?'on':'off'}`;
};

// ---------- family spacing (applied after the layout settles; shapes kept) ----------
// Each family cloud moves as a block along the line to the map's centre. Families
// beyond the core (85% of themes) have their gap to it shrunk to `spacing` of its size.
// default 15%: unlinked one-theme families otherwise sit at 2-4x the core radius
let layout = null, spacing = 0.15, layoutRadius = 0, anim = 0;
const elSpacing = document.getElementById('spacing'), elSpacingVal = document.getElementById('spacingval');
function captureLayout(){
  D.nodes.forEach(n => { n.__b = new THREE.Vector3(n.x, n.y, n.z||0); });
  const c = new THREE.Vector3(); D.nodes.forEach(n => c.add(n.__b)); c.divideScalar(D.nodes.length);
  const d = D.nodes.map(n => n.__b.distanceTo(c)).sort((a,b) => a-b);
  const groups = families(D.nodes, n => n.__b).map(f => ({ ns: f.list, c: new THREE.Vector3(f.x, f.y, f.z), r: f.r }));
  layout = { groups, centre: c, core: d[Math.floor(0.85 * (d.length - 1))] || 0 };
}
function applySpacing(){
  if (!layout) return;
  const { groups, centre, core } = layout; let far = 0;
  groups.forEach(k => {
    const shift = new THREE.Vector3(), v = k.c.clone().sub(centre), dist = v.length(), floor = core + k.r;
    if (dist > floor) shift.copy(v).multiplyScalar((floor + spacing * (dist - floor) - dist) / dist);
    k.ns.forEach(n => { n.__t = n.__b.clone().add(shift); if (n.fx === undefined) { n.fx = n.x; n.fy = n.y; n.fz = n.z||0; }
      if (nodeShown(n)) far = Math.max(far, n.__t.length() + nodeSize(n)); });
  });
  layoutRadius = far; anim = 24;
  Graph.cooldownTicks(30); Graph.d3ReheatSimulation();
}
function stepSpacing(){
  if (!anim || !D) return;
  anim--; const k = anim ? 0.25 : 1;
  D.nodes.forEach(n => { if (!n.__t) return;
    n.fx += (n.__t.x - n.fx) * k; n.fy += (n.__t.y - n.fy) * k; n.fz += (n.__t.z - n.fz) * k; });
}
function setSpacingEnabled(on){
  elSpacing.disabled = !on;
  elSpacingVal.textContent = on ? `${Math.round(spacing*100)}% of gap` : 'settling…';
}
elSpacing.addEventListener('input', () => {
  spacing = elSpacing.value / 100; setSpacingEnabled(true);
  applySpacing(); if (!interacted && !selected) resetView();
});
Graph.onEngineStop(() => {
  if (layout || !D) return;            // later stops follow a spacing change
  captureLayout(); applySpacing(); setSpacingEnabled(true);
  if (!interacted && !fly && !selected) resetView();
});

// pulse active orbs, animate spacing, follow clouds
let _t0 = performance.now();
(function pulse(){
  const dt = (performance.now() - _t0) / 1000;
  stepSpacing();
  if (D) D.nodes.forEach(n => { const o = n.__obj; if (!o) return;
    const p = n.__state==='active' ? (1 + 0.12*Math.sin(dt*4)) : 1;
    const s = o.__base * (o.__mul||1) * p; o.scale.set(s, s, 1); });
  updateClouds();
  requestAnimationFrame(pulse);
})();

// ---------- pin / highlight model ----------
function pinTheme(id, focus){
  const n = byId[id]; if (!n) return;
  if (!pins.includes(id)) pins.push(id);
  enabled.add(id); clearTickerCard(); previewSet = null; selected = n;
  if (focus) flyTo(n);
  refresh(); renderPins(); renderDetail(n); markList();
}
function togglePin(id){ if (enabled.has(id)) enabled.delete(id); else enabled.add(id);
  if (!pins.includes(id)) pins.push(id); refresh(); renderPins(); markList(); }
function unpin(id){ enabled.delete(id); const i = pins.indexOf(id); if (i>=0) pins.splice(i,1);
  refresh(); renderPins(); markList(); }
function resetAll(){ pins.length = 0; enabled.clear(); tickerSet = null; previewSet = null;
  selected = null; hovered = null; document.getElementById('search').value = ''; filter = '';
  resetView(); clearTickerCard(); refresh(); renderPins(); renderDetail(null); renderList(); }

// jump to a ticker: deselect everything, highlight the themes it belongs to
function selectTicker(tk){
  pins.length = 0; enabled.clear(); selected = null; hovered = null; previewSet = null;
  document.getElementById('search').value = tk; filter = tk;
  showTickerCard(tk); renderPins(); renderDetail(null); renderList();
}

// ---------- camera ----------
function flyTo(n){
  if (!n || n.x === undefined) return;
  const eu = new THREE.Euler(pitch,yaw,roll,'YXZ');
  const back = new THREE.Vector3(0,0,1).applyEuler(eu).multiplyScalar(nodeSize(n) + 110);
  const pos = new THREE.Vector3(n.x+back.x, n.y+back.y, n.z+back.z);
  const tmp = cam.position.clone(); cam.position.copy(pos); setLookAt(n); const ty=yaw, tp=pitch;
  cam.position.copy(tmp); fly = { pos, yaw: ty, pitch: tp };
}

// ---------- pinned panel ----------
const elPins = document.getElementById('pins');
function renderPins(){
  if (!pins.length){ elPins.className=''; elPins.innerHTML=''; return; }
  elPins.className = 'show';
  elPins.innerHTML =
    `<div class="pinhdr"><span>Highlighted themes (${enabled.size}/${pins.length})</span><span class="none" data-act="clear">clear all</span></div>` +
    pins.map(id => { const n = byId[id]; const on = enabled.has(id);
      return `<div class="pinrow ${on?'on':'off'}" data-id="${esc(id)}">
        <span class="box" data-act="toggle">${on?'✓':''}</span>
        ${dotHtml(n)}
        <span class="pn" data-act="focus">${esc(id)}</span>
        <span class="ct">${fmtCap(n.market_cap)} · ${n.neighbors.length}🔗</span>
        <span class="rm" data-act="remove" title="remove">✕</span></div>`; }).join('');
  elPins.querySelector('[data-act="clear"]').onclick = resetAll;
  [...elPins.querySelectorAll('.pinrow')].forEach(r => {
    const id = r.dataset.id, n = byId[id];
    r.querySelector('[data-act="toggle"]').onclick = e => { e.stopPropagation(); togglePin(id); };
    r.querySelector('[data-act="remove"]').onclick = e => { e.stopPropagation(); unpin(id); };
    r.querySelector('[data-act="focus"]').onclick = () => { enabled.add(id); selected = n;
      flyTo(n); refresh(); renderPins(); renderDetail(n); markList(); };
    r.onmouseenter = () => { hovered = n; refresh(); };
    r.onmouseleave = () => { if (hovered===n){ hovered = null; refresh(); } };
  });
}
document.getElementById('reset').onclick = resetAll;
document.getElementById('emergingbtn').onclick = () => {
  showEmerging = !showEmerging;
  document.getElementById('emergingbtn').textContent = `Emerging: ${showEmerging?'on':'off'}`;
  Graph.nodeVisibility(nodeShown)
    .linkVisibility(l => showEmerging || !String(endpoints(l)[0]).startsWith('emerging::'));
};

// ---------- theme toggle ----------
const BG = { light:'#eef2f8', dark:'#070b14' };
let theme = 'dark';
function applyTheme(t){ theme = t; document.body.classList.toggle('dark', t==='dark');
  Graph.backgroundColor(BG[t]); document.getElementById('themebtn').textContent = t==='dark'?'☀ Light':'☾ Dark';
  if (D) { buildClouds(); applyColors(); refresh(); } }
document.getElementById('themebtn').onclick = () => applyTheme(theme==='dark'?'light':'dark');

// ---------- sidebar list + search ----------
const elList = document.getElementById('list'), elDetail = document.getElementById('detail'), elCard = document.getElementById('tickercard');
function renderMeta(){
  const when = D.as_of ? `map as of ${D.as_of}` : `built ${String(D.generated_at).replace('T',' ')}`;
  document.getElementById('meta').textContent =
    `${D.n_themes} themes · ${D.n_emerging||0} emerging · ${D.n_links} links · ${D.n_tickers} tickers · ${when}`;
}

let filter = '';
function tickerHit(q){ const U=q.toUpperCase(); return D.ticker_index[U] ? U : null; }
function matchTheme(n, f){ return (n.label||n.id).toLowerCase().includes(f) || n.parent.toLowerCase().includes(f)
    || n.members.some(m => m.ticker.toLowerCase().includes(f)); }
function renderList(){
  const f = filter.toLowerCase();
  const rows = D.nodes.filter(n => !f || matchTheme(n,f)).sort((a,b)=>a.id.localeCompare(b.id));
  elList.innerHTML = rows.map(n => `
    <div class="row" data-id="${esc(n.id)}">
      <span class="ct">${fmtCap(n.market_cap)}</span>
      <span class="nm">${dotHtml(n)}${esc(n.label||n.id)}${n.status==='provisional'?' · emerging':''}</span>
      <span class="pt">${esc(n.parent)} · ${n.primary_count} tickers${n.pending_count?' · '+n.pending_count+' pending':''} · ${n.neighbors.length} connections${priced(n) ? ` · <span class="${pctClass(n.move)}">week ${fmtPct(n.move)}</span>` : ''}</span>
    </div>`).join('') || '<div class="row" style="color:var(--dim)">no matches</div>';
  [...elList.querySelectorAll('.row[data-id]')].forEach(r => {
    const n = byId[r.dataset.id];
    r.onclick = () => pinTheme(n.id, true);
    r.onmouseenter = () => { hovered = n; refresh(); };
    r.onmouseleave = () => { if (hovered===n){ hovered = null; refresh(); } };
  });
  markList();
}
function markList(){ [...elList.querySelectorAll('.row')].forEach(r =>
  r.classList.toggle('sel', enabled.has(r.dataset.id) || (selected && r.dataset.id===selected.id))); }

document.getElementById('search').addEventListener('input', e => {
  filter = e.target.value.trim();
  const tk = tickerHit(filter);
  if (tk) showTickerCard(tk); else clearTickerCard();
  renderList();
});

function showTickerCard(tk){
  const themes = D.ticker_index[tk];
  tickerSet = new Set(themes.map(t => t.theme)); previewSet = null;
  selected = null; hovered = null;
  elCard.className = 'show';
  elCard.innerHTML = `<h3><b>${esc(tk)}</b> belongs to ${themes.length} themes — hover to preview, click to focus</h3><div class="chips">` +
    themes.map(t => `<span class="chip" data-id="${esc(t.theme)}">${esc(t.theme)}<span class="sc">${t.score}</span></span>`).join('') + `</div>`;
  [...elCard.querySelectorAll('.chip[data-id]')].forEach(c => { const id = c.dataset.id;
    c.onclick = () => pinTheme(id, true);
    c.onmouseenter = () => { hovered = byId[id]; refresh(); };
    c.onmouseleave = () => { if (hovered===byId[id]){ hovered = null; refresh(); } };
  });
  refresh();
}
function clearTickerCard(){ if(elCard.className){ elCard.className=''; elCard.innerHTML=''; } if(tickerSet){ tickerSet=null; refresh(); } }

// ---------- detail panel ----------
function bindThemeChips(root){
  [...root.querySelectorAll('[data-id]')].forEach(c => { const id = c.dataset.id; if (!byId[id]) return;
    c.onclick = () => pinTheme(id, true);
    c.onmouseenter = () => { hovered = byId[id]; refresh(); };
    c.onmouseleave = () => { if (hovered===byId[id]){ hovered = null; refresh(); } };
  });
}
function renderDetail(n){
  if (!n){ elDetail.className=''; elDetail.innerHTML=''; return; }
  const conns = n.neighbors.map(o => ({ other:o, links:n.linksByOther[o.id] }))
    .sort((a,b) => Math.max(...b.links.map(l=>l.strength)) - Math.max(...a.links.map(l=>l.strength)));
  const connHtml = conns.map(c => {
    const tags = c.links.map(l => `<span class="rel" style="color:${REL_COLORS[l.relationship]||REL_COLORS.related}">${l.dir==='out'?'→':'←'} ${esc(l.relationship)} ${l.strength.toFixed(2)}</span>`).join(' ');
    return `<div class="conn" data-id="${esc(c.other.id)}"><span>${esc(c.other.id)}</span><span>${tags}</span></div>`;
  }).join('') || '<div class="sub">no graph connections</div>';
  const sibs = (n.siblings||[]).map(s => `<span class="chip" data-id="${esc(s)}">${esc(s)}</span>`).join('');
  const related = (n.related||[]).map(r => byId[r]
      ? `<span class="chip" data-id="${esc(r)}">${esc(r)}</span>` : `<span class="chip" style="cursor:default">${esc(r)}</span>`).join('');
  const members = n.members.map(m => `<span class="chip" data-tk="${esc(m.ticker)}">${esc(m.ticker)}<span class="sc">${m.score}</span></span>`).join('');

  elDetail.className = 'show';
  elDetail.innerHTML = `
    <h2>${dotHtml(n)} ${esc(n.label||n.id)}${n.status==='provisional'?' · EMERGING':''}</h2>
    <div class="sub">parent: <b style="color:var(--desc)">${esc(n.parent)}</b> · <b style="color:var(--desc)">${fmtCap(n.market_cap)}</b> total cap · ${n.primary_count} primary / ${n.total_count} total tickers</div>
    ${hasMoves() ? `<div class="sub">${priced(n) ? `<b class="${pctClass(n.move)}">${esc(moveText(n))}</b>` : esc(moveText(n))}</div>` : ''}
    <div class="desc">${esc(n.description) || '<i>no description</i>'}</div>
    ${n.status==='provisional' ? `<div class="sub">emerging score: <b>${(n.emerging_score||0).toFixed(3)}</b> · closest: <b>${esc(n.closest_theme||'n/a')}</b> · 5d breadth: <b>${((n.breadth_5d||0)*100).toFixed(0)}%</b></div>` : ''}
    <div class="sec">Connections (${conns.length})</div>${connHtml}
    ${sibs ? `<div class="sec">Sibling themes — same parent (${n.siblings.length})</div><div class="chips">${sibs}</div>` : ''}
    ${related ? `<div class="sec">Related (labelled)</div><div class="chips">${related}</div>` : ''}
    <div class="sec">Top tickers (${n.primary_count})</div><div class="chips">${members || '<span class="sub">none</span>'}</div>
    ${n.pending_members&&n.pending_members.length&&n.status!=='provisional' ? `<div class="sec">Pending expansion (${n.pending_count})</div><div class="chips">${n.pending_members.map(m=>`<span class="chip" data-tk="${esc(m.ticker)}">${esc(m.ticker)}<span class="sc">${m.score}</span></span>`).join('')}</div>` : ''}`;

  // theme chips + connection rows: click pins, hover previews the node
  bindThemeChips(elDetail);
  // ticker chips: click jumps to that ticker's themes, hover previews them
  [...elDetail.querySelectorAll('.chip[data-tk]')].forEach(c => { const tk = c.dataset.tk;
    c.onclick = () => selectTicker(tk);
    c.onmouseenter = () => { previewSet = new Set(themesOf(tk)); refresh(); };
    c.onmouseleave = () => { previewSet = null; refresh(); };
  });
  elDetail.scrollTop = 0;
}

// ---------- week summary card ----------
const elWeek = document.getElementById('week');
let weekOpen = true;
function themeChip(s, value){
  const v = value === undefined ? `<span class="sc ${pctClass(s.move)}">${fmtPct(s.move)}</span>` : `<span class="sc">${value}</span>`;
  return byId[s.id] ? `<span class="chip" data-id="${esc(s.id)}" title="${esc(s.id)}">${esc(s.label || pretty(s.id))}${v}</span>`
                    : `<span class="chip off" title="${esc(s.id)}">${esc(s.label || pretty(s.id))}${v}</span>`;
}
function renderWeek(){
  const w = D.week;
  if (!w) {
    elWeek.className = D.week_error ? 'show' : '';
    elWeek.innerHTML = D.week_error ? `<div class="wkhdr"><span>Week summary unavailable</span></div><div class="wkbody"><div class="wknote">${esc(D.week_error)}</div></div>` : '';
    return;
  }
  const m = w.market || {}, ch = w.changes || {}, dom = w.dominant, fam = w.families || {};
  const mk = Object.entries(m).filter(([,v]) => v != null).map(([k,v]) => `${esc(k)} <b class="${pctClass(v)}">${fmtPct(v)}</b>`);
  if (w.themes_up_share != null) mk.push(`${Math.round(w.themes_up_share*100)}% of ${w.themes_ranked} themes up`);
  const news = dom && dom.headlines_list && dom.headlines_list.length ? dom.headlines_list.map(h => {
      const t = esc(h.headline), link = /^https?:\/\//.test(h.url || '') ? `<a href="${esc(h.url)}" target="_blank" rel="noopener noreferrer">${t}</a>` : t;
      return `<div class="wknews">${link} <span class="when">${esc((h.tickers||[]).join(', '))} · ${esc(h.date)}</span></div>`; }).join('') : '';
  const famLine = [fam.best && `strongest <b>${esc(fam.best.label)}</b> <span class="${pctClass(fam.best.move)}">${fmtPct(fam.best.move)}</span>`,
                   fam.worst && `weakest <b>${esc(fam.worst.label)}</b> <span class="${pctClass(fam.worst.move)}">${fmtPct(fam.worst.move)}</span>`].filter(Boolean).join(' · ');
  const nameChip = id => themeChip({ id, label: pretty(id) }, '');
  const changes = [];
  if (ch.vs) {
    changes.push(`<div class="wkstats">vs ${esc(ch.vs)}: ${ch.n_new} new · ${ch.n_dropped} dropped · ${ch.n_emerging} emerging</div>`);
    if (ch.new && ch.new.length) changes.push(`<div class="chips" style="margin-top:5px">${ch.new.map(nameChip).join('')}${ch.n_new > ch.new.length ? `<span class="chip off">+${ch.n_new - ch.new.length} more</span>` : ''}</div>`);
    if (ch.dropped && ch.dropped.length) changes.push(`<div class="chips" style="margin-top:5px">${ch.dropped.map(nameChip).join('')}${ch.n_dropped > ch.dropped.length ? `<span class="chip off">+${ch.n_dropped - ch.dropped.length} more</span>` : ''}</div>`);
  } else changes.push(`<div class="wkstats">${ch.n_emerging || 0} emerging · first archived week, nothing to compare</div>`);
  if (ch.emerging && ch.emerging.length) changes.push(`<div class="chips" style="margin-top:5px">${ch.emerging.map(nameChip).join('')}</div>`);
  const sec = (title, body) => body ? `<div class="sec">${title}</div>${body}` : '';
  elWeek.className = 'show' + (weekOpen ? '' : ' closed');
  elWeek.innerHTML = `
    <div class="wkhdr" id="wkhdr"><span>${esc(w.label)}${w.backfilled ? ' · backfilled' : ''}</span><span class="tg">${weekOpen ? 'hide ▴' : 'show ▾'}</span></div>
    <div class="wkbody">
      <div class="wksum">${esc(w.summary || '')}</div>
      <div class="wkstats">${mk.join(' · ')} · ${esc(fmtDay(w.window_start))} – ${esc(fmtDay(w.window_end))}</div>
      ${sec('Dominant story', dom ? `<div class="chips">${themeChip(dom)}${dom.attention != null ? `<span class="chip off" style="text-decoration:none">news ${dom.attention.toFixed(1)}× usual</span>` : ''}</div>` : '')}
      ${sec(`Headlines · ${esc(dom ? dom.label : '')}`, news)}
      ${sec('Leaders', (w.leaders||[]).length ? `<div class="chips">${w.leaders.map(s => themeChip(s)).join('')}</div>` : '')}
      ${sec('Laggards', (w.laggards||[]).length ? `<div class="chips">${w.laggards.map(s => themeChip(s)).join('')}</div>` : '')}
      ${sec('Most news vs usual', (w.attention||[]).length ? `<div class="chips">${w.attention.map(s => themeChip(s, `${s.attention.toFixed(1)}×`)).join('')}</div>` : '')}
      ${sec('Families', famLine ? `<div class="wkstats" style="margin-top:0">${famLine}</div>` : '')}
      ${sec('Map changes', changes.join(''))}
      <div class="wknote">${(w.notes||[]).map(esc).join(' ')} Built by fixed rules, not written by AI: move = median 5-session close-to-close return of each theme's listed members (themes with ≥5 priced names); news = Finnhub headlines naming a member, per day vs the 4 weeks before; dominant story = largest average of |move z-score| and news z-score.</div>
    </div>`;
  document.getElementById('wkhdr').onclick = () => { weekOpen = !weekOpen; renderWeek(); };
  bindThemeChips(elWeek.querySelector('.wkbody'));
}

// ---------- week picker ----------
const elSel = document.getElementById('weeksel'), elPrev = document.getElementById('wkprev'), elNext = document.getElementById('wknext');
const latestKey = DATA.week ? DATA.week.key : null;
let weeks = [], curKey = latestKey, loadSeq = 0;
const weekCache = {};
function weekOptions(){
  const list = weeks.slice();
  if (latestKey && !list.some(w => w.key === latestKey))
    list.unshift({ key: latestKey, window_end: DATA.week.window_end, dominant: DATA.week.dominant && DATA.week.dominant.label,
                   dominant_move: DATA.week.dominant && DATA.week.dominant.move });
  return list.sort((a,b) => b.key.localeCompare(a.key));
}
function renderWeekPicker(){
  const list = weekOptions();
  document.getElementById('wkrow').style.display = list.length ? '' : 'none';
  elSel.innerHTML = list.map(w => `<option value="${esc(w.key)}">Week ending ${esc(fmtDay(w.window_end || w.key))}${w.key===latestKey?' (latest)':''}${w.dominant ? ' · ' + esc(w.dominant) + ' ' + fmtPct(w.dominant_move) : ''}</option>`).join('');
  elSel.value = curKey || '';
  const i = list.findIndex(w => w.key === curKey);
  elNext.disabled = i <= 0; elPrev.disabled = i < 0 || i >= list.length - 1;
}
async function showWeek(key){
  if (!key || key === curKey || !WEEK_KEY_RE.test(key)) { renderWeekPicker(); return; }
  const seq = ++loadSeq;
  try {
    let src = DATA;
    if (key !== latestKey) {
      if (!weekCache[key]) {
        const r = await fetch(`weeks/${key}.json`);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        weekCache[key] = await r.json();
      }
      src = weekCache[key];
    }
    if (seq !== loadSeq) return;
    curKey = key; loadWeek(src);
    history.replaceState(null, '', key === latestKey ? location.pathname + location.search : `#week=${key}`);
  } catch (e) {
    document.getElementById('meta').textContent = `Could not load ${key}: ${e.message}`;
  }
  renderWeekPicker();
}
elSel.onchange = () => showWeek(elSel.value);
elPrev.onclick = () => { const l = weekOptions(), i = l.findIndex(w => w.key === curKey); if (i >= 0 && i < l.length - 1) showWeek(l[i+1].key); };
elNext.onclick = () => { const l = weekOptions(), i = l.findIndex(w => w.key === curKey); if (i > 0) showWeek(l[i-1].key); };

function loadWeek(src){
  D = prepare(src);
  maxMcap = Math.max(1, ...D.nodes.map(n => n.market_cap || 0));
  setPerfScale(); applyColors();       // before graphData: makeNode reads n.color
  pins.length = 0; enabled.clear(); tickerSet = null; previewSet = null; selected = null; hovered = null;
  filter = ''; document.getElementById('search').value = '';
  layout = null; layoutRadius = 0; anim = 0; interacted = false; fly = null;
  setSpacingEnabled(false);
  // settle the layout synchronously (alpha is ~0.001 after 320 ticks), so it never
  // depends on frame rate and a slow device cannot freeze it half-formed
  Graph.warmupTicks(LAYOUT_TICKS).cooldownTicks(0);
  Graph.graphData({ nodes: D.nodes, links: D.links });
  buildClouds(); resetView();
  clearTickerCard(); refresh(); renderPins(); renderDetail(null); renderList(); renderMeta(); renderWeek();
}

// ---------- starfield (dark mode only ambience; subtle on light) ----------
(function stars(){
  const N = 1400, pos = new Float32Array(N*3);
  for (let i=0;i<N;i++){ const r = 1600 + Math.random()*2600, th = Math.random()*Math.PI*2, ph = Math.acos(2*Math.random()-1);
    pos[i*3]=r*Math.sin(ph)*Math.cos(th); pos[i*3+1]=r*Math.sin(ph)*Math.sin(th); pos[i*3+2]=r*Math.cos(ph); }
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos,3));
  Graph.scene().add(new THREE.Points(geo, new THREE.PointsMaterial({ color:0x9fb4e0, size:1.8, sizeAttenuation:false, transparent:true, opacity:0.5 })));
})();

// ---------- custom fly controls ----------
const cam = Graph.camera();
const ctrls = Graph.controls(); ctrls.enabled = false; ctrls.update = function(){};
const dom = Graph.renderer().domElement;
let yaw = 0, pitch = 0, roll = 0, speed = 6, fly = null, interacted = false;
const keys = {};
function defaultCameraDistance(){
  if (layoutRadius > 0) return Math.max(260, layoutRadius / Math.tan(cam.fov * Math.PI / 360) * 1.05);
  return Math.max(420, D.n_themes * 7);
}
function resetView(){
  fly = null; yaw = 0; pitch = 0; roll = 0;
  cam.position.set(0, 0, defaultCameraDistance());
}
function setLookAt(target){
  const d = new THREE.Vector3(target.x-cam.position.x, target.y-cam.position.y, target.z-cam.position.z).normalize();
  yaw = Math.atan2(-d.x, -d.z); pitch = Math.asin(Math.max(-1,Math.min(1,d.y))); }
dom.addEventListener('pointerdown', e => { if(e.button!==0) return; dom.__drag=true; dom.__px=e.clientX; dom.__py=e.clientY; interacted=true; elGraph.style.cursor='grabbing'; });
window.addEventListener('pointerup', () => { dom.__drag=false; elGraph.style.cursor='grab'; });
window.addEventListener('pointermove', e => { if(!dom.__drag) return; fly=null;
  yaw -= (e.clientX - dom.__px) * 0.0026; pitch -= (e.clientY - dom.__py) * 0.0026;
  pitch = Math.max(-1.45, Math.min(1.45, pitch)); dom.__px = e.clientX; dom.__py = e.clientY; });
dom.addEventListener('wheel', e => { e.preventDefault(); interacted=true;
  const eu = new THREE.Euler(pitch,yaw,roll,'YXZ');
  cam.position.add(new THREE.Vector3(0,0,-1).applyEuler(eu).multiplyScalar(-e.deltaY*0.6)); fly=null;
}, { passive:false });
window.addEventListener('keydown', e => { if(['INPUT','SELECT'].includes(e.target.tagName)) return;
  keys[e.code]=true; interacted=true; if(['Space','KeyW','KeyA','KeyS','KeyD'].includes(e.code)) e.preventDefault(); });
window.addEventListener('keyup', e => { keys[e.code]=false; });
(function flyLoop(){
  if (keys.KeyQ) { roll += 0.025; fly=null; } if (keys.KeyE) { roll -= 0.025; fly=null; }
  const eu = new THREE.Euler(pitch, yaw, roll, 'YXZ');
  const fwd = new THREE.Vector3(0,0,-1).applyEuler(eu), right = new THREE.Vector3(1,0,0).applyEuler(eu), up = new THREE.Vector3(0,1,0);
  const v = new THREE.Vector3();
  if (keys.KeyW) v.add(fwd); if (keys.KeyS) v.sub(fwd);
  if (keys.KeyD) v.add(right); if (keys.KeyA) v.sub(right);
  if (keys.Space) v.add(up); if (keys.ShiftLeft||keys.ShiftRight) v.sub(up);
  if (v.lengthSq() > 0) { v.normalize().multiplyScalar(speed); cam.position.add(v); fly=null; }
  if (fly) { cam.position.lerp(fly.pos, 0.14); yaw += (fly.yaw - yaw) * 0.14; pitch += (fly.pitch - pitch) * 0.14;
    if (cam.position.distanceTo(fly.pos) < 1.2) fly = null; }
  cam.quaternion.setFromEuler(new THREE.Euler(pitch, yaw, roll, 'YXZ'));
  requestAnimationFrame(flyLoop);
})();

// ---------- legend / init ----------
document.getElementById('rellegend').innerHTML =
  Object.entries(REL_COLORS).filter(([k])=>k!=='related')
    .map(([k,v]) => `<div class="li"><span class="sw" style="background:${v}"></span>${k}</div>`).join('') +
  '<div class="li" style="margin-top:6px;color:var(--dim)">orb size = total market cap</div>' +
  '<div class="li" style="color:var(--dim)">☁ cloud = parent family; the largest are named at their centre</div>';

applyTheme('dark');
loadWeek(DATA);
elGraph.style.cursor = 'grab';
renderWeekPicker();
window.addEventListener('resize', () => Graph.width(elGraph.clientWidth).height(elGraph.clientHeight));
fetch('weeks/index.json', { cache:'no-cache' })
  .then(r => r.ok ? r.json() : null)
  .then(m => { if (!m || !Array.isArray(m.weeks)) return;
    weeks = m.weeks.filter(w => w && WEEK_KEY_RE.test(w.key)); renderWeekPicker();
    const h = location.hash.match(/week=(\d{4}-W\d{2})/); if (h) showWeek(h[1]); })
  .catch(() => {});   // opened from disk or archive not published: only the embedded week
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
