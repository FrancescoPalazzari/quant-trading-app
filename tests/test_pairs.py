"""Test del pairs trading."""
import numpy as np
import pandas as pd
import pytest

from backtester.pairs_engine import run_backtest_pairs
from strategies.pairs import analizza_coppia, segnale_pairs, stima_beta


def serie(valori, inizio="2020-01-01"):
    date = pd.bdate_range(inizio, periods=len(valori))
    return pd.Series(valori, index=date, dtype=float)


def coppia_cointegrata(n=800, beta=1.5, seme=0):
    """B è un 'random walk'; A segue B con un rumore che torna sempre a zero."""
    rng = np.random.default_rng(seme)
    log_b = np.log(50) + np.cumsum(rng.normal(0, 0.01, n))
    rumore = np.zeros(n)
    for i in range(1, n):  # processo che torna verso zero (mean reverting)
        rumore[i] = 0.8 * rumore[i - 1] + rng.normal(0, 0.01)
    log_a = 0.3 + beta * log_b + rumore
    return serie(np.exp(log_a)), serie(np.exp(log_b))


def coppia_indipendente(n=800, seme=1):
    rng = np.random.default_rng(seme)
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    b = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return serie(a), serie(b)


def test_stima_beta_ritrova_il_valore_vero():
    a, b = coppia_cointegrata(beta=1.5)
    beta, _ = stima_beta(np.log(a), np.log(b))
    assert beta == pytest.approx(1.5, abs=0.1)


def test_cointegrazione_riconosciuta():
    a, b = coppia_cointegrata()
    assert analizza_coppia(a, b).p_value < 0.05


def test_titoli_indipendenti_non_cointegrati():
    a, b = coppia_indipendente()
    assert analizza_coppia(a, b).p_value > 0.05


def test_segnale_pairs_entrate_e_uscite():
    z = serie([0, 2.5, 1.0, 0.3, -2.5, -1.0, -0.2, np.nan])
    assert segnale_pairs(z, 2.0, 0.5).tolist() == [0, -1, -1, 0, 1, 1, 0, 0]


def test_niente_trading_nel_periodo_di_formazione():
    a, b = coppia_cointegrata()
    analisi = analizza_coppia(a, b, quota_formazione=50)
    formazione = analisi.dati.loc[analisi.dati.index < analisi.inizio_trading, "segnale"]
    assert (formazione == 0).all()


def test_beta_non_usa_il_futuro():
    # Se cambio i prezzi nel periodo di TRADING, beta (stimato in formazione) non cambia.
    a, b = coppia_cointegrata()
    a2 = a.copy()
    a2.iloc[600:] *= 2
    assert analizza_coppia(a, b).beta == pytest.approx(analizza_coppia(a2, b).beta)


def test_backtest_pairs_rendimento_a_mano():
    # beta = 1 → 50% su A e 50% su B. Long spread il giorno 1.
    dati = pd.DataFrame({
        "A": [100, 100, 110],
        "B": [100, 100, 100],
        "segnale": [0, 1, 1],
    }, index=pd.bdate_range("2020-01-01", periods=3))
    r = run_backtest_pairs(dati, beta=1.0, inizio_trading=dati.index[0],
                           capitale_iniziale=1000, commissione=0, slippage=0)
    # Giorno 2: posizione +1, A +10%, B 0% → +0,5 * 10% = +5%
    assert r.capitale_finale == pytest.approx(1050)


def test_backtest_pairs_short_guadagna_se_lo_spread_scende():
    dati = pd.DataFrame({
        "A": [100, 100, 90],
        "B": [100, 100, 100],
        "segnale": [0, -1, -1],
    }, index=pd.bdate_range("2020-01-01", periods=3))
    r = run_backtest_pairs(dati, beta=1.0, inizio_trading=dati.index[0],
                           capitale_iniziale=1000, commissione=0, slippage=0)
    assert r.capitale_finale == pytest.approx(1050)


def test_backtest_pairs_inversione_costa_doppio():
    dati = pd.DataFrame({
        "A": [100] * 4, "B": [100] * 4, "segnale": [1, -1, -1, -1],
    }, index=pd.bdate_range("2020-01-01", periods=4))
    r = run_backtest_pairs(dati, beta=1.0, inizio_trading=dati.index[0],
                           capitale_iniziale=1000, commissione=0.001, slippage=0)
    # entrata (0,1%) + inversione da +1 a -1 (0,2%)
    assert r.capitale_finale == pytest.approx(1000 * 0.999 * 0.998)


def test_strategia_guadagna_su_coppia_cointegrata_senza_costi():
    a, b = coppia_cointegrata(n=1500)
    analisi = analizza_coppia(a, b, finestra_z=40)
    r = run_backtest_pairs(analisi.dati, analisi.beta, analisi.inizio_trading,
                           commissione=0, slippage=0)
    assert r.rendimento_totale > 0
    assert len(r.operazioni) > 3
