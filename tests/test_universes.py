import pytest

from bourse_prediction.cli import build_parser
from bourse_prediction.universes import DEFAULT_UNIVERSE, UNIVERSES, get_universe, resolve_tickers


def test_default_universe_is_global_liquid():
    assert DEFAULT_UNIVERSE == "global_liquid"
    assert len(UNIVERSES[DEFAULT_UNIVERSE]) == 437
    assert {"AAPL", "ASML.AS", "7203.T", "0700.HK"}.issubset(
        UNIVERSES[DEFAULT_UNIVERSE]
    )
    expected = {"AAPL", "MSFT"}
    for name, tickers in UNIVERSES.items():
        if name not in {"all", "global_liquid"}:
            expected.update(tickers)
    assert set(UNIVERSES["all"]) == expected


def test_universes_have_unique_tickers():
    for tickers in UNIVERSES.values():
        assert tickers
        assert len(tickers) == len(set(tickers))


def test_resolve_tickers_supports_universe_and_deduplication():
    assert resolve_tickers(universe="core") == UNIVERSES["core"]
    assert resolve_tickers(tickers=["AAPL", "AAPL", "MSFT"]) == ["AAPL", "MSFT"]
    with pytest.raises(ValueError):
        resolve_tickers(tickers=["AAPL"], universe="core")
    with pytest.raises(ValueError):
        get_universe("unknown")


def test_cli_accepts_universe():
    args = build_parser().parse_args(["backtest", "--universe", "core"])
    assert args.universe == "core"
    assert args.tickers is None
    update_args = build_parser().parse_args(["update", "--data", "prices.csv", "--universe", "core"])
    assert update_args.universe == "core"
