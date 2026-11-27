"""Strumenti per NON ingannarsi: in-sample/out-of-sample, strategie casuali, walk-forward.

Parole chiave
    in-sample      = i dati che usi per scegliere/ottimizzare la strategia
    out-of-sample  = dati che la strategia non ha mai "visto" durante le scelte
    walk-forward   = ripetere "ottimizza sul passato → prova sul futuro" avanzando nel tempo
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from backtester.engine import run_backtest
from backtester.metrics import periodi_per_anno, rendimento_annuo, sharpe_ratio

GRIGLIA_MEDIE = [
    {"finestra_breve": b, "finestra_lunga": l}
    for b, l in itertools.product([5, 10, 20, 30, 50, 75, 100], [50, 100, 150, 200, 250])
    if b < l
]


def _sharpe_e_cagr(prezzi: pd.Series, segnale: pd.Series, commissione: float, slippage: float):
    """Backtest veloce di un pezzo di storia: restituisce (Sharpe, rendimento annuo)."""
    r = run_backtest(prezzi, segnale, 10_000, commissione, slippage, calcola_operazioni=False)
    g = r.giornaliero
    return (sharpe_ratio(g["rendimento_strategia"], periodi_per_anno(g.index)),
            rendimento_annuo(g["capitale"]))


def dividi(prezzi: pd.Series, quota_in: float) -> pd.Timestamp:
    """Data che separa in-sample (prima) e out-of-sample (da qui in poi)."""
    return prezzi.index[int(len(prezzi) * quota_in / 100)]


def in_vs_out(prezzi, Strategia, combinazioni, quota_in=60, commissione=0.001, slippage=0.0005):
    """Per ogni combinazione di parametri: Sharpe nella parte 'in' e nella parte 'out'.

    I segnali si calcolano su tutta la serie (usano solo il passato, quindi va bene:
    così le medie lunghe sono già "pronte" all'inizio della parte out), ma il
    backtest si fa separatamente sui due pezzi.
    """
    taglio = dividi(prezzi, quota_in)
    righe = []
    for params in combinazioni:
        segnale = Strategia(**params).genera_segnali(prezzi)
        s_in, c_in = _sharpe_e_cagr(prezzi[prezzi.index < taglio], segnale[segnale.index < taglio],
                                    commissione, slippage)
        s_out, c_out = _sharpe_e_cagr(prezzi[prezzi.index >= taglio], segnale[segnale.index >= taglio],
                                      commissione, slippage)
        righe.append({**params, "sharpe_in": s_in, "sharpe_out": s_out,
                      "cagr_in": c_in, "cagr_out": c_out})
    return pd.DataFrame(righe), taglio


def segnali_casuali(indice: pd.DatetimeIndex, n: int = 100, prob_cambio: float = 0.03, seme: int = 0):
    """n strategie che decidono 'a caso' quando entrare e uscire.

    Ogni giorno, con probabilità prob_cambio, la strategia cambia idea (dentro ↔ fuori).
    Non c'è NESSUNA logica: qualsiasi risultato buono è pura fortuna.
    """
    rng = np.random.default_rng(seme)
    cambi = rng.random((len(indice), n)) < prob_cambio
    stato_iniziale = rng.integers(0, 2, n)
    # Il numero di cambi accumulati, pari o dispari, dice se siamo dentro o fuori.
    stato = (np.cumsum(cambi, axis=0) + stato_iniziale) % 2
    return pd.DataFrame(stato, index=indice, columns=[f"casuale_{i + 1}" for i in range(n)])


def strategie_casuali_in_vs_out(prezzi, n=100, quota_in=60, commissione=0.001, slippage=0.0005, seme=0):
    taglio = dividi(prezzi, quota_in)
    segnali = segnali_casuali(prezzi.index, n, seme=seme)
    righe = []
    for col in segnali:
        s = segnali[col]
        s_in, _ = _sharpe_e_cagr(prezzi[prezzi.index < taglio], s[s.index < taglio], commissione, slippage)
        s_out, _ = _sharpe_e_cagr(prezzi[prezzi.index >= taglio], s[s.index >= taglio], commissione, slippage)
        righe.append({"strategia": col, "sharpe_in": s_in, "sharpe_out": s_out})
    return pd.DataFrame(righe), taglio


def walk_forward(prezzi, Strategia, combinazioni, anni_training=3, anni_test=1,
                 commissione=0.001, slippage=0.0005):
    """Ottimizzazione onesta.

    Per ogni finestra:
      1. guardo solo gli ultimi 'anni_training' anni e scelgo i parametri con lo Sharpe migliore;
      2. li uso, senza toccarli, per i successivi 'anni_test' anni;
      3. avanzo e ripeto.
    Mettendo in fila tutti i periodi di test ottengo un risultato "out-of-sample" onesto.
    """
    segnali = {i: Strategia(**p).genera_segnali(prezzi) for i, p in enumerate(combinazioni)}
    inizio = prezzi.index[0] + pd.DateOffset(years=anni_training)
    segnale_wf = pd.Series(np.nan, index=prezzi.index)
    finestre = []
    while inizio + pd.DateOffset(days=30) < prezzi.index[-1]:
        fine = inizio + pd.DateOffset(years=anni_test)
        nel_training = (prezzi.index >= inizio - pd.DateOffset(years=anni_training)) & (prezzi.index < inizio)
        nel_test = (prezzi.index >= inizio) & (prezzi.index < fine)
        punteggi = {i: _sharpe_e_cagr(prezzi[nel_training], s[nel_training], commissione, slippage)[0]
                    for i, s in segnali.items()}
        migliore = max(punteggi, key=lambda i: -np.inf if np.isnan(punteggi[i]) else punteggi[i])
        segnale_wf[nel_test] = segnali[migliore][nel_test]
        finestre.append({"inizio test": inizio.date(), "fine test": min(fine, prezzi.index[-1]).date(),
                         **combinazioni[migliore], "sharpe nel training": punteggi[migliore]})
        inizio = fine

    validi = segnale_wf.notna()
    if validi.sum() < 50:
        raise ValueError("Periodo troppo corto per il walk-forward: allarga le date.")
    risultato = run_backtest(prezzi[validi], segnale_wf[validi], 10_000, commissione, slippage)
    return risultato, pd.DataFrame(finestre)


def portafoglio_equipesato(prezzi: pd.DataFrame) -> pd.Series:
    """Valore di un portafoglio che investe la stessa cifra su ogni titolo all'inizio e poi tiene."""
    prezzi = prezzi.dropna()
    return (prezzi / prezzi.iloc[0]).mean(axis=1) * 10_000
