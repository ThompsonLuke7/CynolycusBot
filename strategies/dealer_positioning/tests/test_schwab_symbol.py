from strategies.dealer_positioning.schwab_adapter import _chain_symbol_candidates, schwab_symbol


def test_index_roots_map_to_dollar_symbols():
    # Bare "SPX" returns HTTP 400 on the chains endpoint; "$SPX" serves SPX + SPXW (verified 2026-12-07).
    assert schwab_symbol("SPX") == "$SPX"
    assert schwab_symbol("spxw") == "$SPX"
    assert schwab_symbol("^SPX") == "$SPX"
    assert schwab_symbol("$SPX") == "$SPX"
    assert schwab_symbol("NDX") == "$NDX"
    assert schwab_symbol("XSP") == "$XSP"
    assert _chain_symbol_candidates("SPX") == ["$SPX"]


def test_equity_symbols_pass_through():
    assert schwab_symbol("spy") == "SPY"
    assert _chain_symbol_candidates("QQQ") == ["QQQ"]
