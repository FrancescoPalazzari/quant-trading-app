"""Test del backtester.

Ogni test costruisce un caso così semplice che sappiamo il risultato
GIUSTO a mano, e controlla che il codice dia proprio quello.
Lancia i test con:   python -m pytest
"""
import pandas as pd
import pytest

from backtester import run_backtest


def serie(valori):
    """Crea una serie di prezzi con date giornaliere finte."""
    date = pd.date_range("2024-01-01", periods=len(valori), freq="D")
    return pd.Series(valori, index=date, dtype=float)


def test_sempre_fuori_il_capitale_non_cambia():
    prezzi = serie([100, 110, 90, 120])
    risultato = run_backtest(prezzi, serie([0, 0, 0, 0]), capitale_iniziale=1000)
    assert risultato.capitale_finale == pytest.approx(1000)
    assert risultato.operazioni.empty


def test_sempre_dentro_senza_costi_uguale_a_compra_e_tieni():
    # Segnale 1 dal giorno 0 -> investiti dal giorno 1, come chi compra
    # alla chiusura del giorno 0 e tiene: 100 -> 120 = +20%.
    prezzi = serie([100, 110, 90, 120])
    risultato = run_backtest(prezzi, serie([1, 1, 1, 1]), commissione=0, slippage=0)
    assert risultato.rendimento_totale == pytest.approx(0.20)
    assert risultato.rendimento_totale == pytest.approx(risultato.rendimento_compra_e_tieni)


def test_niente_look_ahead_il_segnale_vale_dal_giorno_dopo():
    # Il segnale si accende il giorno 1, proprio quando il prezzo raddoppia.
    # Un backtest con look-ahead guadagnerebbe +100%. Quello giusto no:
    # entriamo dal giorno 2, quando il prezzo resta fermo.
    prezzi = serie([100, 200, 200])
    risultato = run_backtest(prezzi, serie([0, 1, 1]), commissione=0, slippage=0)
    assert risultato.rendimento_totale == pytest.approx(0.0)


def test_costi_di_un_operazione_andata_e_ritorno():
    # Prezzo fermo: guadagno zero, quindi restano solo i costi.
    # Entrata: 0,1% + 0,05% = 0,15%. Uscita: altri 0,15%.
    prezzi = serie([100, 100, 100, 100])
    risultato = run_backtest(prezzi, serie([1, 1, 0, 0]), capitale_iniziale=1000,
                             commissione=0.001, slippage=0.0005)
    atteso = 1000 * (1 - 0.0015) * (1 - 0.0015)
    assert risultato.capitale_finale == pytest.approx(atteso)


def test_rendimento_composto_con_costi():
    # Giorno 1: +10% meno 0,15% di costo di entrata. Giorno 2: +10%.
    prezzi = serie([100, 110, 121])
    risultato = run_backtest(prezzi, serie([1, 1, 1]), capitale_iniziale=1000,
                             commissione=0.001, slippage=0.0005)
    atteso = 1000 * (1 + 0.10 - 0.0015) * (1 + 0.10)
    assert risultato.capitale_finale == pytest.approx(atteso)


def test_elenco_operazioni():
    prezzi = serie([100, 100, 110, 110, 100, 100, 120])
    segnale = serie([1, 1, 0, 0, 1, 1, 1])
    risultato = run_backtest(prezzi, segnale, commissione=0, slippage=0)
    op = risultato.operazioni
    assert len(op) == 2
    # Prima operazione: compro a 100, vendo a 110 -> +10%, chiusa.
    assert op.loc[0, "prezzo_entrata"] == 100
    assert op.loc[0, "prezzo_uscita"] == 110
    assert op.loc[0, "rendimento"] == pytest.approx(0.10)
    assert bool(op.loc[0, "chiusa"]) is True
    # Seconda: compro a 100 (giorno 4), ancora aperta all'ultimo giorno a 120.
    assert op.loc[1, "rendimento"] == pytest.approx(0.20)
    assert bool(op.loc[1, "chiusa"]) is False


def test_rendimento_operazione_include_i_costi():
    prezzi = serie([100, 100, 100])
    risultato = run_backtest(prezzi, serie([1, 0, 0]), commissione=0.001, slippage=0)
    assert risultato.operazioni.loc[0, "rendimento"] == pytest.approx(0.999 * 0.999 - 1)


@pytest.mark.parametrize(
    "prezzi, segnale, kwargs",
    [
        ([100, None, 120], [0, 0, 0], {}),          # prezzo mancante
        ([100, -5, 120], [0, 0, 0], {}),            # prezzo negativo
        ([100, 110, 120], [0, 2, 0], {}),           # segnale non valido
        ([100, 110, 120], [0, 1, 0], {"commissione": -0.01}),
        ([100, 110, 120], [0, 1, 0], {"capitale_iniziale": 0}),
    ],
)
def test_input_non_validi_danno_errore(prezzi, segnale, kwargs):
    with pytest.raises(ValueError):
        run_backtest(serie(prezzi), serie(segnale), **kwargs)
