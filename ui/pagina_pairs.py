"""Pagina 2: pairs trading su due titoli."""
import streamlit as st

from backtester.pairs_engine import run_backtest_pairs
from strategies.pairs import PARAMETRI, SPIEGAZIONE, analizza_coppia
from ui.charts import grafico_coppia
from ui.tutor import pulsante_tutor
from ui.common import (capitale_drawdown_operazioni, cursori_parametri, date_periodo,
                       input_costi, metriche_principali, scarica_o_ferma, scheda_spiegazione)


def pagina():
    with st.sidebar:
        st.header("Impostazioni")
        col1, col2 = st.columns(2)
        ticker_a = col1.text_input("Titolo A", "KO", help="Esempi di coppie: KO/PEP, "
                                   "EWA/EWC, GLD/GDX, V/MA, XOM/CVX").strip().upper()
        ticker_b = col2.text_input("Titolo B", "PEP").strip().upper()
        inizio, fine = date_periodo()
        st.subheader("Parametri della strategia")
        valori = cursori_parametri(PARAMETRI, "pairs")
        capitale, commissione, slippage = input_costi()

    scheda_spiegazione("Pairs trading", SPIEGAZIONE)
    if ticker_a == ticker_b:
        st.error("Scegli due titoli diversi.")
        st.stop()

    a = scarica_o_ferma(ticker_a, inizio, fine)
    b = scarica_o_ferma(ticker_b, inizio, fine)
    try:
        analisi = analizza_coppia(a, b, **valori)
    except ValueError as errore:
        st.error(str(errore))
        st.stop()

    # ---------- Il test: la coppia ha senso? ----------
    st.subheader(f"La coppia {ticker_a} / {ticker_b}")
    c1, c2, c3 = st.columns(3)
    c1.metric("p-value cointegrazione", f"{analisi.p_value:.3f}",
              help="Test di Engle-Granger sul periodo di formazione. Sotto 0,05 = probabile cointegrazione.")
    c2.metric("Beta (copertura)", f"{analisi.beta:.2f}",
              help=f"Per ogni 1 € su {ticker_a} usiamo circa {abs(analisi.beta):.2f} € su {ticker_b}.")
    c3.metric("Correlazione dei rendimenti", f"{analisi.correlazione:.2f}",
              help="Quanto si muovono insieme giorno per giorno (da -1 a 1). "
                   "Attenzione: correlazione non vuol dire cointegrazione!")
    if analisi.p_value < 0.05:
        st.success("Nel periodo di formazione la coppia risulta cointegrata (p < 0,05). "
                   "Buon segno, ma non garantisce che il legame continui nel periodo di trading.")
    else:
        st.warning("Nel periodo di formazione la coppia NON risulta cointegrata (p ≥ 0,05). "
                   "Lo spread potrebbe non tornare alla media: la strategia poggia su basi deboli.")

    st.caption(f"Area grigia = periodo di formazione (fino al {analisi.inizio_trading:%d/%m/%Y}): "
               "qui stimiamo beta e facciamo il test, senza fare trading.")
    st.plotly_chart(grafico_coppia(analisi, ticker_a, ticker_b, valori["z_entrata"], valori["z_uscita"]),
                    width="stretch")

    risultato = run_backtest_pairs(analisi.dati, analisi.beta, analisi.inizio_trading,
                                   capitale, commissione, slippage)
    metriche = metriche_principali(risultato, "Risultati nel periodo di trading")
    st.caption(f"Qui 'compra e tieni' = metà capitale su {ticker_a} e metà su {ticker_b}, "
               "nello stesso periodo di trading. Il pairs trading non punta a battere il mercato "
               "quando sale, ma a guadagnare in modo indipendente da esso.")
    capitale_drawdown_operazioni(risultato)

    pulsante_tutor({
        "Pagina": "Pairs trading (strategia long/short su due titoli)",
        "Coppia": f"{ticker_a} / {ticker_b}",
        "Periodo di formazione (stima di beta e test)": f"{analisi.dati.index[0]:%d/%m/%Y} - {analisi.inizio_trading:%d/%m/%Y}",
        "Periodo di trading (risultati)": f"{analisi.inizio_trading:%d/%m/%Y} - {analisi.dati.index[-1]:%d/%m/%Y}",
        "p-value cointegrazione (Engle-Granger, formazione)": f"{analisi.p_value:.3f}",
        "Beta di copertura": f"{analisi.beta:.2f}",
        "Correlazione dei rendimenti": f"{analisi.correlazione:.2f}",
        "Parametri": ", ".join(f"{p.etichetta} = {valori[p.nome]}" for p in PARAMETRI),
        "Costi per operazione": f"commissione {commissione:.2%}, slippage {slippage:.2%}",
        "Operazioni fatte": len(risultato.operazioni),
        "Nota": "qui 'Compra e tieni' = metà capitale su ciascun titolo",
    }, metriche, nome="pairs")
