"""Strategia 7: un classificatore di machine learning.

IDEA IN UNA FRASE
    Invece di scrivere noi la regola ("compra se la media breve supera la
    lunga"), diamo al computer tanti indicatori ("feature") e gli chiediamo di
    imparare DA SOLO, dagli esempi passati, se nei prossimi giorni il prezzo
    salirà o scenderà.

LE TRE REGOLE D'ORO PER NON INGANNARSI
    1. Le feature del giorno t usano solo prezzi fino al giorno t.
    2. Si addestra sul PASSATO e si verifica sul FUTURO (divisione cronologica,
       mai casuale: mescolare i giorni farebbe "vedere" il futuro al modello).
    3. Tra addestramento e test lasciamo un "cuscinetto" di h giorni: l'obiettivo
       degli ultimi giorni di training guarda h giorni avanti, cioè dentro il test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategies.base import Parametro
from strategies.rsi import calcola_rsi

SPIEGAZIONE = {
    "intuizione": (
        "Calcoliamo per ogni giorno una decina di indicatori (rendimenti recenti, distanza "
        "dalle medie mobili, RSI, volatilità...). Per i giorni passati sappiamo anche cosa è "
        "successo dopo: il prezzo è salito o sceso nei h giorni successivi? Il modello "
        "studia questi esempi e cerca delle regolarità. Poi, sui giorni che non ha mai visto, "
        "stima la probabilità di salita: se supera la soglia, stiamo investiti."
    ),
    "formula": (
        r"y_t = \begin{cases} 1 & P_{t+h} > P_t \\ 0 & \text{altrimenti} \end{cases} \qquad "
        r"\hat{p}_t = \Pr(y_t = 1 \mid \text{feature}_t) \qquad "
        r"segnale_t = 1 \text{ se } \hat{p}_t > soglia"
    ),
    "quando_funziona": (
        "Quando nei dati c'è davvero una regolarità stabile nel tempo. Nei prezzi giornalieri "
        "è rarissimo: il 'segnale' è debole e il 'rumore' è enorme."
    ),
    "quando_fallisce": (
        "Quasi sempre, se non stai attento: un modello potente impara a memoria il passato "
        "(accuratezza altissima in addestramento) ma non sa prevedere il futuro "
        "(accuratezza da moneta lanciata nel test). Questo è l'OVERFITTING."
    ),
}

MODELLI = ["Regressione logistica", "Random forest"]

PARAMETRI = [
    Parametro("quota_training", "Quota di storia per l'addestramento (%)", 30, 90, 70, passo=5,
              aiuto="Il modello impara su questa prima parte. Il resto è il test, mai visto prima."),
    Parametro("orizzonte", "Orizzonte di previsione (giorni)", 1, 20, 5,
              aiuto="Il modello prova a prevedere se tra h giorni il prezzo sarà più alto di oggi."),
    Parametro("soglia", "Investi se la probabilità di salita supera", 0.40, 0.80, 0.55, passo=0.01),
    Parametro("profondita", "Profondità degli alberi (solo random forest)", 1, 25, 3,
              aiuto="Più è alta, più il modello è 'potente'... e più rischia di imparare a memoria."),
]

DESCRIZIONE_FEATURE = {
    "rend_1g": "Rendimento dell'ultimo giorno",
    "rend_5g": "Rendimento degli ultimi 5 giorni",
    "rend_20g": "Rendimento degli ultimi 20 giorni",
    "rend_60g": "Rendimento degli ultimi 60 giorni",
    "dist_media20": "Distanza del prezzo dalla media a 20 giorni",
    "dist_media50": "Distanza del prezzo dalla media a 50 giorni",
    "dist_media200": "Distanza del prezzo dalla media a 200 giorni",
    "rsi14": "RSI a 14 giorni",
    "volatilita20": "Volatilità degli ultimi 20 giorni",
    "volatilita_rel": "Volatilità a 20 giorni rispetto a quella a 100",
}


def calcola_feature(prezzi: pd.Series) -> pd.DataFrame:
    """Gli 'ingredienti' che diamo al modello. Ognuno usa SOLO il passato."""
    r = prezzi.pct_change()
    vol20 = r.rolling(20).std()
    return pd.DataFrame({
        "rend_1g": r,
        "rend_5g": prezzi.pct_change(5),
        "rend_20g": prezzi.pct_change(20),
        "rend_60g": prezzi.pct_change(60),
        "dist_media20": prezzi / prezzi.rolling(20).mean() - 1,
        "dist_media50": prezzi / prezzi.rolling(50).mean() - 1,
        "dist_media200": prezzi / prezzi.rolling(200).mean() - 1,
        "rsi14": calcola_rsi(prezzi, 14),
        "volatilita20": vol20,
        "volatilita_rel": vol20 / r.rolling(100).std(),
    })


def calcola_obiettivo(prezzi: pd.Series, orizzonte: int) -> pd.Series:
    """1 se tra 'orizzonte' giorni il prezzo è più alto di oggi, altrimenti 0.

    ATTENZIONE: questa colonna guarda nel FUTURO (shift negativo). È giusto così,
    è la "risposta" che il modello deve imparare. Ma non deve MAI finire tra le
    feature, e gli ultimi giorni (senza futuro noto) restano NaN.
    """
    futuro = prezzi.shift(-orizzonte)
    y = (futuro > prezzi).astype(float)
    y[futuro.isna()] = np.nan
    return y


def crea_modello(nome_modello: str, profondita: int = 3):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if nome_modello == "Regressione logistica":
        # StandardScaler: porta tutte le feature sulla stessa scala (media 0, dev.std 1).
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if nome_modello == "Random forest":
        return RandomForestClassifier(n_estimators=200, max_depth=int(profondita),
                                      min_samples_leaf=5, random_state=0, n_jobs=-1)
    raise ValueError(f"Modello sconosciuto: {nome_modello}")


@dataclass
class RisultatoML:
    dati: pd.DataFrame            # prezzo, probabilità, segnale
    accuratezza_train: float
    accuratezza_test: float
    accuratezza_base: float       # quella di chi dice sempre la risposta più frequente
    quota_salite_test: float
    importanza: pd.Series
    inizio_test: pd.Timestamp
    n_train: int
    n_test: int


def addestra_e_prevedi(
    prezzi: pd.Series,
    nome_modello: str = "Regressione logistica",
    quota_training: float = 70,
    orizzonte: int = 5,
    soglia: float = 0.55,
    profondita: int = 3,
) -> RisultatoML:
    from sklearn.metrics import accuracy_score

    orizzonte = int(orizzonte)
    if orizzonte < 1:
        raise ValueError("L'orizzonte deve essere almeno 1 giorno.")
    if not 0 < soglia < 1:
        raise ValueError("La soglia deve essere tra 0 e 1.")

    X = calcola_feature(prezzi)
    y = calcola_obiettivo(prezzi, orizzonte)
    validi = X.notna().all(axis=1)
    X, y, p = X[validi], y[validi], prezzi[validi]
    if len(X) < 300:
        raise ValueError("Servono più dati: allarga il periodo (almeno ~2 anni dopo i primi 200 giorni).")

    n_split = int(len(X) * quota_training / 100)
    # Regola 3: togliamo dal training gli ultimi 'orizzonte' giorni, la cui risposta
    # dipende da prezzi che stanno nel periodo di test.
    X_train = X.iloc[: n_split - orizzonte]
    y_train = y.iloc[: n_split - orizzonte]
    X_test = X.iloc[n_split:]
    y_test = y.iloc[n_split:]
    if len(X_train) < 200 or len(X_test) < 50:
        raise ValueError("Periodo di addestramento o di test troppo corto: cambia la quota o le date.")

    modello = crea_modello(nome_modello, profondita)
    modello.fit(X_train, y_train.astype(int))

    prob_test = modello.predict_proba(X_test)[:, 1]
    prob = pd.Series(np.nan, index=X.index)
    prob.iloc[n_split:] = prob_test
    segnale = (prob > soglia).astype(int)  # NaN (periodo di training) → 0: niente trading

    # Accuratezza: valutiamo solo i giorni in cui conosciamo la risposta vera.
    noti = y_test.notna()
    acc_train = accuracy_score(y_train.astype(int), modello.predict(X_train))
    acc_test = accuracy_score(y_test[noti].astype(int), (prob_test[noti.to_numpy()] > 0.5).astype(int))
    quota_su = float(y_test[noti].mean())

    dati = pd.DataFrame({"prezzo": p, "prob_salita_%": prob * 100, "segnale": segnale})
    return RisultatoML(
        dati=dati,
        accuratezza_train=float(acc_train),
        accuratezza_test=float(acc_test),
        accuratezza_base=max(quota_su, 1 - quota_su),
        quota_salite_test=quota_su,
        importanza=_importanza(modello, X.columns),
        inizio_test=X.index[n_split],
        n_train=len(X_train),
        n_test=len(X_test),
    )


def _importanza(modello, colonne) -> pd.Series:
    """Quanto 'pesa' ogni feature nelle decisioni del modello (somma = 1)."""
    if hasattr(modello, "feature_importances_"):
        valori = modello.feature_importances_
    else:  # regressione logistica: grandezza dei coefficienti (feature già standardizzate)
        valori = np.abs(modello[-1].coef_[0])
    imp = pd.Series(valori, index=colonne)
    imp = imp / imp.sum() if imp.sum() > 0 else imp
    imp.index = [DESCRIZIONE_FEATURE.get(c, c) for c in imp.index]
    return imp.sort_values()
