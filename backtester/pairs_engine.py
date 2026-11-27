"""Backtest del pairs trading: due titoli, posizioni long e short.

COME DIVIDIAMO IL CAPITALE TRA LE DUE GAMBE
    Con beta = 1,5 vogliamo 1,5 volte più B che A. Mettiamo quindi:
        peso_A = 1 / (1 + |beta|)          es. 40%
        peso_B = |beta| / (1 + |beta|)     es. 60%
    In totale muoviamo il 100% del capitale (40% su A e 60% su B).

RENDIMENTO DI UN GIORNO
    Posizione +1 (long spread):  + peso_A * r_A  -  peso_B * r_B
    Posizione -1 (short spread): - peso_A * r_A  +  peso_B * r_B
    (se beta fosse negativo, il segno della gamba B si inverte)

Semplificazioni (oneste!): ribilanciamo i pesi ogni giorno, la vendita allo
scoperto non costa interessi e la liquidità non rende. Nella realtà lo short
ha un costo e non sempre è possibile.
"""
from __future__ import annotations

import pandas as pd

from backtester.engine import BacktestResult


def run_backtest_pairs(
    dati: pd.DataFrame,
    beta: float,
    inizio_trading: pd.Timestamp,
    capitale_iniziale: float = 10_000.0,
    commissione: float = 0.001,
    slippage: float = 0.0005,
) -> BacktestResult:
    """dati: colonne A, B (prezzi) e segnale (-1/0/+1), come da analizza_coppia()."""
    if capitale_iniziale <= 0:
        raise ValueError("Il capitale iniziale deve essere positivo.")
    if commissione < 0 or slippage < 0:
        raise ValueError("Commissione e slippage non possono essere negativi.")

    d = dati.loc[dati.index >= inizio_trading]
    peso_a = 1 / (1 + abs(beta))
    peso_b = abs(beta) / (1 + abs(beta))
    segno_b = 1 if beta >= 0 else -1

    r_a = d["A"].pct_change().fillna(0.0)
    r_b = d["B"].pct_change().fillna(0.0)
    rend_spread = peso_a * r_a - segno_b * peso_b * r_b

    # Come sempre: il segnale di oggi diventa posizione da domani.
    posizione = d["segnale"].shift(1).fillna(0.0)
    # Passare da +1 a -1 vuol dire chiudere E riaprire: costa il doppio.
    cambio = posizione.diff().abs().fillna(posizione.abs())
    costi = cambio * (commissione + slippage)

    rend_strategia = posizione * rend_spread - costi
    capitale = capitale_iniziale * (1 + rend_strategia).cumprod()

    # Termine di paragone: compra e tieni metà A e metà B.
    rend_bh = 0.5 * r_a + 0.5 * r_b
    capitale_bh = capitale_iniziale * (1 + rend_bh).cumprod()

    giornaliero = pd.DataFrame({
        "prezzo": d["A"],
        "segnale": d["segnale"],
        "posizione": posizione,
        "rendimento_titolo": rend_bh,
        "costi": costi,
        "rendimento_strategia": rend_strategia,
        "capitale": capitale,
        "capitale_compra_e_tieni": capitale_bh,
    })
    return BacktestResult(giornaliero, _operazioni_pairs(giornaliero), float(capitale_iniziale))


def _operazioni_pairs(g: pd.DataFrame) -> pd.DataFrame:
    """Un'operazione = un periodo continuo con la stessa posizione (≠ 0)."""
    righe = []
    pos = g["posizione"].to_numpy()
    cap = g["capitale"].to_numpy()
    inizio = None
    for i in range(len(g)):
        if inizio is not None and pos[i] != pos[inizio]:
            # Chiusa: il capitale di oggi include già il costo di uscita.
            righe.append(_riga(g, inizio, i, cap, chiusa=True))
            inizio = None
        if inizio is None and pos[i] != 0:
            inizio = i
    if inizio is not None:
        righe.append(_riga(g, inizio, len(g) - 1, cap, chiusa=False))
    colonne = ["entrata", "uscita", "direzione", "rendimento", "chiusa"]
    return pd.DataFrame(righe, columns=colonne)


def _riga(g, i_entrata, i_uscita, cap, chiusa):
    capitale_prima = cap[i_entrata - 1] if i_entrata > 0 else cap[0]
    return {
        "entrata": g.index[i_entrata],
        "uscita": g.index[i_uscita],
        "direzione": "long A / short B" if g["posizione"].iloc[i_entrata] > 0 else "short A / long B",
        "rendimento": float(cap[i_uscita] / capitale_prima - 1),
        "chiusa": chiusa,
    }
