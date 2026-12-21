from bourse_prediction.global_universe import GLOBAL_LIQUID_TICKERS

UNIVERSES = {
    "core": ["SPY", "QQQ", "DIA", "IWM", "VTI"],
    "global": ["SPY", "QQQ", "VTI", "VEA", "VWO"],
    "sectors": ["XLK", "XLF", "XLE", "XLV", "XLI"],
    "extended": [
        "SPY",
        "QQQ",
        "DIA",
        "IWM",
        "VTI",
        "VEA",
        "VWO",
        "XLK",
        "XLF",
        "XLE",
        "XLV",
        "XLI",
    ],
}

all_tickers = {"AAPL", "MSFT"}
for universe in UNIVERSES.values():
    all_tickers.update(universe)
UNIVERSES["all"] = sorted(all_tickers)
UNIVERSES["global_liquid"] = sorted(GLOBAL_LIQUID_TICKERS)

DEFAULT_UNIVERSE = "global_liquid"
UNIVERSE_LABELS = {
    "core": "Cœur US : S&P 500, Nasdaq-100, Dow Jones, small caps et marché total",
    "global": "Monde : États-Unis développé et marchés émergents",
    "sectors": "Secteurs : technologie, finance, énergie, santé et industrie",
    "extended": "Univers élargi combinant indices, marché total, international et secteurs",
    "all": "Tickers du projet (14 valeurs)",
    "global_liquid": "Monde liquide : 437 actions et ETF validés",
}


def get_universe(name: str) -> list[str]:
    if name not in UNIVERSES:
        raise ValueError(f"Univers inconnu : {name}. Choix : {', '.join(UNIVERSES)}")
    return list(UNIVERSES[name])


def resolve_tickers(
    tickers: list[str] | None = None,
    universe: str | None = None,
) -> list[str] | None:
    if universe and tickers:
        raise ValueError("Utilisez --universe ou --tickers, pas les deux")
    if universe:
        return get_universe(universe)
    if tickers:
        return list(dict.fromkeys(tickers))
    return None
