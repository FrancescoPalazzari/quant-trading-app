"""Pagina 3: strategia con machine learning."""
from datetime import date

import plotly.graph_objects as go
import streamlit as st

from backtester import run_backtest
from strategies.ml import MODELLI, PARAMETRI, SPIEGAZIONE, addestra_e_prevedi
from ui.charts import grafico_prezzo_e_segnali
from ui.tutor import pulsante_tutor
from ui.common import (capitale_drawdown_operazioni, cursori_parametri, date_periodo,
                       input_costi, metriche_principali, scarica_o_ferma, scheda_spiegazione)


class _VistaGrafico:
    """Piccolo adattatore per riusare il grafico prezzo + pannello sotto."""

    colonne_sul_prezzo: list = []
    colonne_sotto = ["prob_salita_%"]

    def __init__(self, soglia):
        self.soglia = soglia

    def livelli_sotto(self):
        return [(self.soglia * 100, "soglia"), (50, "50%")]


def pagina():
    with st.sidebar:
        st.header("Impostazioni")
        nome_modello = st.selectbox("Modello", MODELLI, help="La regressione logistica è semplice "
                                    "(traccia una 'linea' tra salite e discese). La random forest "
                                    "combina centinaia di alberi di decisione: è molto più potente.")
        ticker = st.text_input("Titolo, ETF o cripto", "SPY").strip().upper()
        inizio, fine = date_periodo(date(2010, 1, 1))
        st.subheader("Parametri")
        valori = cursori_parametri(PARAMETRI, "ml")
        capitale, commissione, slippage = input_costi()

    scheda_spiegazione("Machine learning", SPIEGAZIONE)

    prezzi = scarica_o_ferma(ticker, inizio, fine)
    try:
        with st.spinner("Addestro il modello..."):
            ris = addestra_e_prevedi(prezzi, nome_modello, **valori)
    except ValueError as errore:
        st.error(str(errore))
        st.stop()

    # ---------- Il modello ha imparato qualcosa? ----------
    st.subheader("Il modello ha imparato qualcosa?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuratezza in addestramento", f"{ris.accuratezza_train:.1%}",
              help=f"Sui {ris.n_train} giorni che il modello ha studiato.")
    c2.metric("Accuratezza nel test", f"{ris.accuratezza_test:.1%}",
              f"{ris.accuratezza_test - ris.accuratezza_base:+.1%} vs riferimento",
              help=f"Sui {ris.n_test} giorni che il modello NON ha mai visto. È l'unico numero che conta.")
    c3.metric("Riferimento (risposta fissa)", f"{ris.accuratezza_base:.1%}",
              help=f"Nel test il prezzo è salito nel {ris.quota_salite_test:.0%} dei casi. Chi dice "
                   "sempre 'sale' (o sempre 'scende') ottiene questa accuratezza senza alcun modello.")

    distacco = ris.accuratezza_train - ris.accuratezza_test
    if distacco > 0.10:
        st.error(f"⚠️ Overfitting! In addestramento il modello indovina il {ris.accuratezza_train:.0%} "
                 f"delle volte, nel test solo il {ris.accuratezza_test:.0%}. Ha imparato a memoria il "
                 "passato invece di trovare regole generali. Prova a ridurre la profondità degli alberi.")
    if ris.accuratezza_test <= ris.accuratezza_base:
        st.warning("Nel test il modello NON batte chi risponde sempre allo stesso modo. "
                   "In pratica non ha trovato nulla di utile nei dati.")
    elif distacco <= 0.10:
        st.info("Il modello batte il riferimento nel test. Interessante, ma prima di fidarti: "
                "funzionerebbe anche su altri titoli e altri periodi? (Ne parliamo nella Fase 6.)")

    with st.expander("🧩 Quali feature usa di più il modello?"):
        fig = go.Figure(go.Bar(x=ris.importanza.values * 100, y=ris.importanza.index, orientation="h"))
        fig.update_layout(height=380, xaxis_title="Importanza (%)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Importanza alta non vuol dire che la feature 'funziona': vuol dire solo che il "
                   "modello la usa molto. Un modello in overfitting può usare molto anche il rumore.")

    # ---------- Backtest sul solo periodo di test ----------
    test = ris.dati.loc[ris.dati.index >= ris.inizio_test]
    risultato = run_backtest(test["prezzo"], test["segnale"], capitale, commissione, slippage)
    metriche = metriche_principali(risultato, f"Risultati nel periodo di test ({ris.inizio_test:%d/%m/%Y} → oggi)")

    st.markdown("**Prezzo, segnali e probabilità di salita stimata dal modello**")
    indicatori = test[["prob_salita_%"]]
    st.plotly_chart(grafico_prezzo_e_segnali(risultato.giornaliero, _VistaGrafico(valori["soglia"]),
                                             indicatori), width="stretch")
    capitale_drawdown_operazioni(risultato)

    pulsante_tutor({
        "Pagina": "Strategia con machine learning (previsione: il prezzo salirà?)",
        "Titolo": ticker,
        "Modello": nome_modello,
        "Parametri": ", ".join(f"{p.etichetta} = {valori[p.nome]}" for p in PARAMETRI),
        "Giorni di addestramento / di test": f"{ris.n_train} / {ris.n_test}",
        "Accuratezza in addestramento": f"{ris.accuratezza_train:.1%}",
        "Accuratezza nel test": f"{ris.accuratezza_test:.1%}",
        "Accuratezza di riferimento (risposta sempre uguale)": f"{ris.accuratezza_base:.1%}",
        "Feature più usate": ", ".join(ris.importanza.sort_values(ascending=False).index[:3]),
        "Costi per operazione": f"commissione {commissione:.2%}, slippage {slippage:.2%}",
        "Nota": "le metriche sono calcolate solo sul periodo di test",
    }, metriche, nome="ml")
