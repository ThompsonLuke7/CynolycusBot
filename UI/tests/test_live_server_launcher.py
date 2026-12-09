import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_live_server_dealer_ranker_flags_are_supported_by_combined_server() -> None:
    launcher = (REPO_ROOT / "scripts/run_live_server.sh").read_text()
    combined = (REPO_ROOT / "UI/combined_server.py").read_text()
    launcher_flags = set(re.findall(r'"(--dealer-ranker-[a-z-]+)"', launcher))
    parser_flags = set(
        re.findall(r'parser\.add_argument\(\s*"(--dealer-ranker-[a-z-]+)"', combined)
    )

    assert launcher_flags <= parser_flags, (
        "unsupported Dealer Ranker launcher flags: "
        + ", ".join(sorted(launcher_flags - parser_flags))
    )


def test_ace_candidate_tape_defaults_on_and_is_owned_by_launcher() -> None:
    launcher = (REPO_ROOT / "scripts/run_live_server.sh").read_text()
    assert 'ACE_CANDIDATE_TAPE:-1' in launcher
    assert '-m scripts.discord_ledger.capture_ace_candidate_tape' in launcher
    assert 'ACE_TAPE_OWNED=1' in launcher
    assert 'kill "$ACE_TAPE_PID"' in launcher


def test_schwab_book_recorder_defaults_on_and_survives_server_shutdown() -> None:
    launcher = (REPO_ROOT / "scripts/run_live_server.sh").read_text()
    assert 'SCHWAB_BOOK_RECORDER:-1' in launcher
    assert '-m scripts.stream_recorder.schwab_book_recorder' in launcher
    assert '--pid-file "$BOOK_RECORDER_PID_FILE"' in launcher
    cleanup = launcher[launcher.index("cleanup() {"):launcher.index("trap cleanup")]
    # A server restart must not leave a gap in the only depth history we have.
    assert "BOOK_RECORDER" not in cleanup
