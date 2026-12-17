from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
BUILDER = REPO_ROOT / "themes/dynamic_theme/viz/build_theme_explorer.py"
ARTIFACT = REPO_ROOT / "themes/dynamic_theme/viz/theme_explorer.html"


def test_reset_view_control_restores_the_default_camera() -> None:
    for document in (BUILDER, ARTIFACT):
        source = document.read_text(encoding="utf-8")

        assert 'title="Clear selections and reset camera"' in source
        assert "⌂ Reset view" in source
        assert "function defaultCameraDistance()" in source
        assert "function resetView()" in source
        assert "cam.position.set(0, 0, defaultCameraDistance());" in source
        assert "resetView();" in source


def test_viewer_has_family_clouds_island_spacing_and_week_picker() -> None:
    for document in (BUILDER, ARTIFACT):
        source = document.read_text(encoding="utf-8")

        # clouds around each parent family, toggleable
        assert "function buildClouds()" in source
        assert 'id="cloudbtn"' in source
        # spacing is applied after the layout settles and keeps group shapes
        assert 'id="spacing" type="range"' in source
        assert "Graph.onEngineStop(() => {" in source
        assert "captureLayout(); applySpacing();" in source
        # past weeks come from the published archive; the newest week is embedded
        assert 'id="weeksel"' in source
        assert "fetch('weeks/index.json'" in source
        assert "fetch(`weeks/${key}.json`)" in source
        assert "WEEK_KEY_RE.test(key)" in source
        assert "function renderWeek()" in source


def test_viewer_colours_nodes_by_week_move_and_hides_close_labels() -> None:
    for document in (BUILDER, ARTIFACT):
        source = document.read_text(encoding="utf-8")

        # week move is the default colour; a toggle falls back to family colours
        assert "DEFAULT_COLORS = { mode:'perf', pos:'#22c55e', neg:'#ef4444' }" in source
        assert 'id="perfmode"' in source
        assert "d.week && d.week.theme_moves" in source
        # up/down pickers recolour live and are remembered in the browser
        assert 'type="color" id="colpos"' in source and 'type="color" id="colneg"' in source
        assert "localStorage.setItem(COLOR_PREFS_KEY" in source
        assert "o.__mat.color.set(n.color)" in source
        # family names are sized on screen and hidden once the camera is close
        assert "function labelPx(c, f, farRef)" in source
        assert "c.label.visible = L.px > 0" in source


def test_artifact_embeds_this_weeks_summary() -> None:
    import json

    html = ARTIFACT.read_text(encoding="utf-8")
    start = html.index("const DATA = ") + len("const DATA = ")
    payload = json.loads(html[start:html.index("\n", start)].rstrip(";"))
    assert payload.get("as_of")
    week = payload.get("week")
    assert week, payload.get("week_error")
    assert week["key"].startswith("20") and "-W" in week["key"]
    assert week["summary"]
    # node colours: a move for every theme that has priced members
    assert week["theme_moves"]
    assert set(week["theme_moves"]) <= {n["id"] for n in payload["nodes"]}
