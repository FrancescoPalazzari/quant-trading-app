"""Tabella delle metriche con formattazione leggibile."""
from __future__ import annotations

import math

import pandas as pd

PERCENTUALI = {
    "Rendimento totale", "Rendimento annuo (CAGR)", "Volatilità annua",
    "Max drawdown", "Win rate", "Tempo investito", "Guadagno medio", "Perdita media",
}


def _formatta(nome: str, valore: float) -> str:
    if valore is None or (isinstance(valore, float) and math.isnan(valore)):
        return "n/d"
    if nome in PERCENTUALI:
        return f"{valore:.1%}"
    return f"{valore:.2f}"


def formatta_metriche(tabella: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {col: [_formatta(nome, v) for nome, v in tabella[col].items()] for col in tabella.columns},
        index=tabella.index,
    )
