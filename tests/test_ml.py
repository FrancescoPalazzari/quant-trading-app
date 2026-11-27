"""Test della strategia con machine learning: soprattutto, niente sbirciate nel futuro."""
import numpy as np
import pandas as pd
import pytest

from strategies.ml import addestra_e_prevedi, calcola_feature, calcola_obiettivo


def prezzi_casuali(n=1500, seme=0):
    rng = np.random.default_rng(seme)
    date = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))), index=date)


def test_obiettivo_calcolato_a_mano():
    prezzi = pd.Series([10, 11, 9, 12, 12.0], index=pd.bdate_range("2020-01-01", periods=5))
    y = calcola_obiettivo(prezzi, orizzonte=1)
    assert y.iloc[:4].tolist() == [1, 0, 1, 0]   # 11>10, 9<11, 12>9, 12 non > 12
    assert np.isnan(y.iloc[-1])                  # l'ultimo giorno non ha futuro


def test_le_feature_non_guardano_il_futuro():
    a = prezzi_casuali()
    b = a.copy()
    b.iloc[1000:] *= 2
    fa, fb = calcola_feature(a), calcola_feature(b)
    pd.testing.assert_frame_equal(fa.iloc[:1000], fb.iloc[:1000])


def test_niente_segnali_nel_periodo_di_addestramento():
    ris = addestra_e_prevedi(prezzi_casuali(), quota_training=70)
    training = ris.dati.loc[ris.dati.index < ris.inizio_test, "segnale"]
    assert (training == 0).all()


def test_le_previsioni_del_test_non_dipendono_dal_futuro_lontano():
    # Il modello è addestrato solo sul passato: cambiare gli ultimi prezzi non deve
    # cambiare la probabilità stimata nei primi giorni di test.
    a = prezzi_casuali()
    b = a.copy()
    b.iloc[-100:] *= 1.5
    ra, rb = addestra_e_prevedi(a), addestra_e_prevedi(b)
    primi = ra.dati.index[ra.dati.index >= ra.inizio_test][:50]
    pd.testing.assert_series_equal(ra.dati.loc[primi, "prob_salita_%"],
                                   rb.dati.loc[primi, "prob_salita_%"])


def test_su_prezzi_casuali_il_modello_non_batte_il_caso():
    # Su una passeggiata casuale non c'è niente da imparare: l'accuratezza nel test
    # deve restare vicina al riferimento (e lontana da risultati "miracolosi").
    ris = addestra_e_prevedi(prezzi_casuali(seme=3), "Random forest", profondita=3)
    assert ris.accuratezza_test < ris.accuratezza_base + 0.08


def test_alberi_profondi_fanno_overfitting():
    p = prezzi_casuali(seme=4)
    profondo = addestra_e_prevedi(p, "Random forest", profondita=20)
    assert profondo.accuratezza_train > 0.95                       # impara a memoria
    assert profondo.accuratezza_train - profondo.accuratezza_test > 0.3


def test_importanza_somma_a_uno():
    ris = addestra_e_prevedi(prezzi_casuali(), "Regressione logistica")
    assert ris.importanza.sum() == pytest.approx(1.0)
    assert len(ris.importanza) == 10


def test_dati_insufficienti():
    with pytest.raises(ValueError):
        addestra_e_prevedi(prezzi_casuali(n=250))
