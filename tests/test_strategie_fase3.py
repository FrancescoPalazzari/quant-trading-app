"""Test delle strategie della Fase 3 (momentum, RSI, Bollinger, breakout)."""
import numpy as np
import pandas as pd
import pytest

from strategies import STRATEGIE
from strategies.base import segnale_con_memoria
from strategies.bollinger import BollingerMeanReversion
from strategies.breakout import Breakout
from strategies.momentum import Momentum
from strategies.rsi import RSIMeanReversion, calcola_rsi


def serie(valori):
    date = pd.date_range("2024-01-01", periods=len(valori), freq="D")
    return pd.Series(valori, index=date, dtype=float)


def prezzi_casuali(n=400, seme=0):
    rng = np.random.default_rng(seme)
    return serie(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))))


# ---------- segnale con memoria ----------

def test_segnale_con_memoria_resta_dentro_fino_all_uscita():
    entrata = serie([0, 1, 0, 0, 0, 1, 0]).astype(bool)
    uscita = serie([0, 0, 0, 1, 0, 0, 0]).astype(bool)
    assert segnale_con_memoria(entrata, uscita).tolist() == [0, 1, 1, 0, 0, 1, 1]


def test_segnale_con_memoria_ignora_uscita_se_gia_fuori():
    entrata = serie([0, 0, 0]).astype(bool)
    uscita = serie([1, 1, 1]).astype(bool)
    assert segnale_con_memoria(entrata, uscita).tolist() == [0, 0, 0]


# ---------- momentum ----------

def test_momentum_calcolato_a_mano():
    prezzi = serie([100, 100, 110, 90, 80])
    strat = Momentum(finestra=2, soglia=0)
    mom = strat.indicatori(prezzi)["momentum_%"]
    assert mom.iloc[2] == pytest.approx(10.0)    # 110 / 100 - 1
    assert mom.iloc[3] == pytest.approx(-10.0)   # 90 / 100 - 1
    assert strat.genera_segnali(prezzi).tolist() == [0, 0, 1, 0, 0]


def test_momentum_soglia():
    prezzi = serie([100, 100, 105])
    assert Momentum(2, soglia=10).genera_segnali(prezzi).iloc[-1] == 0
    assert Momentum(2, soglia=4).genera_segnali(prezzi).iloc[-1] == 1


# ---------- RSI ----------

def test_rsi_solo_rialzi_vale_100_e_solo_ribassi_vale_0():
    assert calcola_rsi(serie(range(1, 30)), 14).iloc[-1] == pytest.approx(100)
    assert calcola_rsi(serie(range(30, 1, -1)), 14).iloc[-1] == pytest.approx(0)


def test_rsi_prezzo_fermo_vale_50():
    assert calcola_rsi(serie([100] * 30), 14).iloc[-1] == pytest.approx(50)


def test_rsi_sempre_tra_0_e_100():
    rsi = calcola_rsi(prezzi_casuali(), 14).dropna()
    assert rsi.between(0, 100).all()


def test_rsi_compra_nel_calo_e_vende_al_rimbalzo():
    # 10 giorni di calo, poi 10 di salita.
    prezzi = serie(list(range(120, 100, -2)) + list(range(102, 122, 2)))
    segnale = RSIMeanReversion(periodo=3, soglia_acquisto=30, soglia_vendita=60).genera_segnali(prezzi)
    assert segnale.iloc[:10].max() == 1      # durante il calo compra
    assert segnale.iloc[-1] == 0             # alla fine della salita è uscito


# ---------- Bollinger ----------

def test_bollinger_bande_simmetriche():
    ind = BollingerMeanReversion(finestra=5, k=2).indicatori(prezzi_casuali())
    sopra = ind["banda_superiore"] - ind["centro"]
    sotto = ind["centro"] - ind["banda_inferiore"]
    pd.testing.assert_series_equal(sopra, sotto, check_names=False)


def test_bollinger_entra_sotto_la_banda_esce_alla_media():
    prezzi = serie([100] * 10 + [90, 92, 101, 101])
    segnale = BollingerMeanReversion(finestra=5, k=1.5).genera_segnali(prezzi)
    assert segnale.iloc[10] == 1   # crollo a 90: sotto la banda inferiore
    assert segnale.iloc[12] == 0   # torna sopra la media: esce


# ---------- breakout ----------

def test_breakout_entra_sul_nuovo_massimo_esce_sul_nuovo_minimo():
    prezzi = serie([10, 11, 10, 11, 10, 13, 14, 13.5, 9, 10])
    segnale = Breakout(finestra_entrata=4, finestra_uscita=2).genera_segnali(prezzi)
    assert segnale.iloc[4] == 0    # nessun nuovo massimo
    assert segnale.iloc[5] == 1    # 13 > massimo dei 4 giorni prima (11)
    assert segnale.iloc[7] == 1    # 13,5 non è sotto il minimo dei 2 giorni prima (13, 14)
    assert segnale.iloc[8] == 0    # 9 < minimo dei 2 giorni prima (14, 13,5)


def test_breakout_il_canale_non_include_oggi():
    prezzi = serie([1, 2, 3, 4, 5])
    ind = Breakout(2, 2).indicatori(prezzi)
    assert ind["massimo_canale"].iloc[-1] == 4   # max(3, 4), non 5


# ---------- regole comuni a TUTTE le strategie ----------

@pytest.mark.parametrize("Classe", list(STRATEGIE.values()), ids=list(STRATEGIE))
def test_ogni_strategia_produce_solo_0_e_1(Classe):
    segnale = Classe(**Classe.valori_default()).genera_segnali(prezzi_casuali())
    assert set(segnale.unique()) <= {0, 1}


@pytest.mark.parametrize("Classe", list(STRATEGIE.values()), ids=list(STRATEGIE))
def test_ogni_strategia_non_guarda_il_futuro(Classe):
    # Se cambio i prezzi FUTURI, i segnali di OGGI non devono cambiare.
    a = prezzi_casuali(seme=1)
    b = a.copy()
    b.iloc[300:] = b.iloc[300:] * 3
    strat = Classe(**Classe.valori_default())
    pd.testing.assert_series_equal(strat.genera_segnali(a).iloc[:300],
                                   strat.genera_segnali(b).iloc[:300])


@pytest.mark.parametrize("Classe", list(STRATEGIE.values()), ids=list(STRATEGIE))
def test_ogni_strategia_ha_spiegazione_completa(Classe):
    for chiave in ["intuizione", "formula", "quando_funziona", "quando_fallisce"]:
        assert Classe.spiegazione.get(chiave)
