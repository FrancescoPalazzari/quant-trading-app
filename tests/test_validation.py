"""Test degli strumenti della pagina "Errori comuni"."""
import numpy as np
import pandas as pd
import pytest

from backtester import run_backtest
from backtester.validation import (GRIGLIA_MEDIE, in_vs_out, portafoglio_equipesato,
                                   segnali_casuali, strategie_casuali_in_vs_out, walk_forward)
from strategies.moving_average import MovingAverageCrossover


def prezzi_casuali(n=2000, seme=0):
    rng = np.random.default_rng(seme)
    date = pd.bdate_range("2012-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))), index=date)


def test_look_ahead_gonfia_i_risultati():
    # Segnale "perfetto" che conosce il rendimento di oggi: con look-ahead sembra
    # una macchina da soldi, eseguito correttamente (il giorno dopo) no.
    p = prezzi_casuali()
    segnale = (p.pct_change() > 0).astype(int)
    onesto = run_backtest(p, segnale, commissione=0, slippage=0)
    barato = run_backtest(p, segnale, commissione=0, slippage=0, con_look_ahead=True)
    assert barato.rendimento_totale > 100 * max(onesto.rendimento_totale, 0.01)


def test_griglia_solo_breve_minore_di_lunga():
    assert all(c["finestra_breve"] < c["finestra_lunga"] for c in GRIGLIA_MEDIE)


def test_in_vs_out_una_riga_per_combinazione():
    tab, taglio = in_vs_out(prezzi_casuali(), MovingAverageCrossover, GRIGLIA_MEDIE[:5], quota_in=60)
    assert len(tab) == 5
    assert {"sharpe_in", "sharpe_out"} <= set(tab.columns)


def test_segnali_casuali_solo_0_e_1_e_riproducibili():
    idx = pd.bdate_range("2020-01-01", periods=300)
    a = segnali_casuali(idx, n=10, seme=1)
    b = segnali_casuali(idx, n=10, seme=1)
    assert set(np.unique(a.to_numpy())) <= {0, 1}
    pd.testing.assert_frame_equal(a, b)


def test_la_migliore_strategia_casuale_non_si_ripete():
    # La lezione chiave: scegliere la migliore "in-sample" tra 100 strategie a caso
    # dà uno Sharpe alto in-sample, ma fuori campione torna nella media.
    tab, _ = strategie_casuali_in_vs_out(prezzi_casuali(seme=2), n=100, seme=3)
    migliore = tab.loc[tab["sharpe_in"].idxmax()]
    assert migliore["sharpe_in"] > tab["sharpe_in"].median() + 0.5
    assert migliore["sharpe_out"] < migliore["sharpe_in"]


def test_walk_forward_copre_solo_il_periodo_dopo_il_primo_training():
    p = prezzi_casuali(n=1600)
    risultato, finestre = walk_forward(p, MovingAverageCrossover, GRIGLIA_MEDIE[:6], anni_training=2)
    assert risultato.giornaliero.index[0] >= p.index[0] + pd.DateOffset(years=2)
    assert len(finestre) >= 3


def test_walk_forward_non_usa_il_futuro():
    # Cambiare i prezzi dell'ultimo anno non deve cambiare i parametri scelti prima.
    p = prezzi_casuali(n=1600)
    q = p.copy()
    q.iloc[-250:] *= np.linspace(1, 3, 250)
    _, fa = walk_forward(p, MovingAverageCrossover, GRIGLIA_MEDIE[:6], anni_training=2)
    _, fb = walk_forward(q, MovingAverageCrossover, GRIGLIA_MEDIE[:6], anni_training=2)
    pd.testing.assert_frame_equal(fa.iloc[:-1], fb.iloc[:-1])


def test_portafoglio_equipesato():
    idx = pd.bdate_range("2020-01-01", periods=2)
    prezzi = pd.DataFrame({"X": [10, 20], "Y": [50, 50]}, index=idx, dtype=float)
    # metà raddoppia, metà resta ferma → +50%
    assert portafoglio_equipesato(prezzi).iloc[-1] == pytest.approx(15_000)
