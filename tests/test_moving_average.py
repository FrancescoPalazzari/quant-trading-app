"""Test della strategia a incrocio di medie mobili."""
import pandas as pd
import pytest

from strategies.moving_average import MovingAverageCrossover


def serie(valori):
    date = pd.date_range("2024-01-01", periods=len(valori), freq="D")
    return pd.Series(valori, index=date, dtype=float)


def test_medie_calcolate_a_mano():
    prezzi = serie([1, 2, 3, 4, 5])
    ind = MovingAverageCrossover(2, 3).indicatori(prezzi)
    assert ind["media_breve"].iloc[-1] == pytest.approx((4 + 5) / 2)
    assert ind["media_lunga"].iloc[-1] == pytest.approx((3 + 4 + 5) / 3)


def test_trend_al_rialzo_poi_al_ribasso():
    prezzi = serie([10, 10, 10, 11, 12, 13, 12, 10, 8, 6])
    segnale = MovingAverageCrossover(2, 4).genera_segnali(prezzi)
    # Prima che esista la media lunga (3 giorni) restiamo fuori.
    assert segnale.iloc[:3].tolist() == [0, 0, 0]
    # Quando il prezzo sale, la media breve supera la lunga: dentro.
    assert segnale.iloc[4] == 1
    # Alla fine il prezzo crolla: fuori.
    assert segnale.iloc[-1] == 0


def test_il_segnale_non_guarda_il_futuro():
    # Cambiare l'ultimo prezzo non deve cambiare i segnali dei giorni prima.
    a = serie([10, 11, 12, 13, 14, 15, 16])
    b = a.copy()
    b.iloc[-1] = 1
    strat = MovingAverageCrossover(2, 3)
    pd.testing.assert_series_equal(
        strat.genera_segnali(a).iloc[:-1], strat.genera_segnali(b).iloc[:-1]
    )


@pytest.mark.parametrize("breve, lunga", [(50, 20), (20, 20), (0, 10)])
def test_parametri_non_validi(breve, lunga):
    with pytest.raises(ValueError):
        MovingAverageCrossover(breve, lunga)
