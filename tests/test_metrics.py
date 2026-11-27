"""Test delle metriche, con casi che si possono verificare a mano."""
import math

import numpy as np
import pandas as pd
import pytest

from backtester import run_backtest
from backtester.metrics import (
    calcola_metriche,
    max_drawdown,
    periodi_per_anno,
    rendimento_annuo,
    sharpe_ratio,
    serie_drawdown,
    volatilita_annua,
    win_rate,
    guadagno_medio,
    perdita_media,
)


def serie(valori, freq="D", inizio="2024-01-01"):
    date = pd.date_range(inizio, periods=len(valori), freq=freq)
    return pd.Series(valori, index=date, dtype=float)


def test_drawdown_calcolato_a_mano():
    # Sale a 120, scende a 90 (-25% dal massimo), risale a 130 (nuovo massimo).
    capitale = serie([100, 120, 90, 130])
    assert serie_drawdown(capitale).tolist() == pytest.approx([0, 0, -0.25, 0])
    assert max_drawdown(capitale) == pytest.approx(-0.25)


def test_drawdown_zero_se_sale_sempre():
    assert max_drawdown(serie([100, 101, 102, 103])) == 0


def test_cagr_raddoppio_in_due_anni():
    # Da 100 a 400 in 2 anni esatti: 100 → 200 → 400, cioè +100% l'anno.
    date = pd.to_datetime(["2020-01-01", "2022-01-01"])
    capitale = pd.Series([100.0, 400.0], index=date)
    # 731 giorni / 365,25 ≈ 2,001 anni: risultato quasi esattamente 100%
    assert rendimento_annuo(capitale) == pytest.approx(1.0, abs=0.002)


def test_periodi_per_anno_dai_dati():
    giornaliero = pd.date_range("2020-01-01", "2023-01-01", freq="D")
    assert periodi_per_anno(giornaliero) == pytest.approx(365.25, rel=0.01)
    lavorativi = pd.bdate_range("2020-01-01", "2023-01-01")
    assert periodi_per_anno(lavorativi) == pytest.approx(261, rel=0.01)


def test_volatilita_e_sharpe_a_mano():
    # Rendimenti alternati +1% e -1% (il primo 0 viene ignorato).
    r = serie([0, 0.01, -0.01, 0.01, -0.01])
    dev = np.std([0.01, -0.01, 0.01, -0.01], ddof=1)
    assert volatilita_annua(r, 252) == pytest.approx(dev * math.sqrt(252))
    assert sharpe_ratio(r, 252) == pytest.approx(0.0)


def test_sharpe_positivo_se_guadagni_con_poco_rischio():
    r = serie([0, 0.010, 0.012, 0.009, 0.011])
    assert sharpe_ratio(r, 252) > 10


def test_sharpe_non_definito_se_nessuna_variazione():
    assert math.isnan(sharpe_ratio(serie([0, 0, 0, 0]), 252))


def test_win_rate_solo_operazioni_chiuse():
    op = pd.DataFrame({
        "rendimento": [0.05, -0.02, 0.03, 0.50],
        "chiusa": [True, True, True, False],  # l'ultima è ancora aperta: non conta
    })
    assert win_rate(op) == pytest.approx(2 / 3)


def test_win_rate_senza_operazioni():
    vuoto = pd.DataFrame(columns=["rendimento", "chiusa"])
    assert math.isnan(win_rate(vuoto))


def test_tabella_completa_su_un_backtest():
    prezzi = serie([100, 110, 99, 120, 130, 117])
    segnale = serie([1, 1, 0, 1, 1, 1])
    risultato = run_backtest(prezzi, segnale, commissione=0, slippage=0)
    tab = calcola_metriche(risultato)

    assert list(tab.columns) == ["Strategia", "Compra e tieni"]
    # Il compra e tieni va da 100 a 117.
    assert tab.loc["Rendimento totale", "Compra e tieni"] == pytest.approx(0.17)
    # Max drawdown del compra e tieni: da 130 a 117 = -10%.
    assert tab.loc["Max drawdown", "Compra e tieni"] == pytest.approx(-0.10)
    # Il totale della strategia coincide con quello calcolato dal backtester.
    assert tab.loc["Rendimento totale", "Strategia"] == pytest.approx(risultato.rendimento_totale)
    assert tab.loc["Tempo investito", "Compra e tieni"] == 1.0


def test_guadagno_e_perdita_media():
    op = pd.DataFrame({
        "rendimento": [0.10, 0.02, -0.30, 0.50],
        "chiusa": [True, True, True, False],   # l'ultima è aperta: non conta
    })
    assert guadagno_medio(op) == pytest.approx(0.06)
    assert perdita_media(op) == pytest.approx(-0.30)
