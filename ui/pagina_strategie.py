"""Pagina 1: una strategia su un singolo titolo."""
import streamlit as st

from backtester import run_backtest
from strategies import STRATEGIE
from ui.charts import grafico_prezzo_e_segnali
from ui.tutor import pulsante_tutor
from ui.common import (capitale_drawdown_operazioni, cursori_parametri, date_periodo,
                       input_costi, metriche_principali, scarica_o_ferma, scheda_spiegazione)


def pagina():
    with st.sidebar:
        st.header("Impostazioni")
        nome_strategia = st.selectbox("Strategia", list(STRATEGIE))
        ticker = st.text_input("Titolo, ETF o cripto", "SPY",
                               help="Esempi: SPY, AAPL, BTC-USD, ENI.MI").strip().upper()
        inizio, fine = date_periodo()
        st.subheader("Parametri della strategia")
        Strategia = STRATEGIE[nome_strategia]
        # Ogni strategia descrive i suoi parametri: qui creiamo un cursore per ognuno.
        valori_parametri = cursori_parametri(Strategia.parametri, nome_strategia)
        capitale, commissione, slippage = input_costi()

    scheda_spiegazione(nome_strategia, Strategia.spiegazione)

    try:
        strategia = Strategia(**valori_parametri)
    except ValueError as errore:
        st.error(str(errore))
        st.stop()

    prezzi = scarica_o_ferma(ticker, inizio, fine)
    if len(prezzi) <= strategia.giorni_minimi:
        st.error("Troppi pochi giorni di dati per questi parametri: allarga il periodo.")
        st.stop()

    segnale = strategia.genera_segnali(prezzi)
    risultato = run_backtest(prezzi, segnale, capitale, commissione, slippage)

    metriche = metriche_principali(risultato, f"Risultati su {ticker}")
    st.markdown("**Prezzo e segnali**")
    st.plotly_chart(grafico_prezzo_e_segnali(risultato.giornaliero, strategia,
                                             strategia.indicatori(prezzi)), width="stretch")
    capitale_drawdown_operazioni(risultato)

    pulsante_tutor({
        "Pagina": "Strategia su un singolo titolo",
        "Titolo": ticker,
        "Periodo": f"{prezzi.index[0]:%d/%m/%Y} - {prezzi.index[-1]:%d/%m/%Y}",
        "Strategia": nome_strategia,
        "Parametri": ", ".join(f"{p.etichetta} = {valori_parametri[p.nome]}" for p in Strategia.parametri),
        "Costi per operazione": f"commissione {commissione:.2%}, slippage {slippage:.2%}",
        "Operazioni fatte": len(risultato.operazioni),
    }, metriche, nome="strategie")
