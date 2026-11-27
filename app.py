"""Punto di ingresso dell'app.  Avviala con:   python -m streamlit run app.py

Questo file fa solo due cose: imposta la pagina e il menu di navigazione.
Il contenuto di ogni pagina sta nella cartella ui/.
"""
import streamlit as st

from ui import pagina_errori, pagina_ml, pagina_pairs, pagina_strategie
from ui.disclaimer import mostra_avviso

st.set_page_config(page_title="Laboratorio di trading quantitativo", page_icon="📈", layout="wide")

pagine = st.navigation([
    st.Page(pagina_strategie.pagina, title="Strategie su un titolo", icon="📈",
            url_path="strategie", default=True),
    st.Page(pagina_pairs.pagina, title="Pairs trading", icon="🔗", url_path="pairs"),
    st.Page(pagina_ml.pagina, title="Machine learning", icon="🤖", url_path="ml"),
    st.Page(pagina_errori.pagina, title="Errori comuni", icon="⚠️", url_path="errori"),
])

st.title("📈 Laboratorio di trading quantitativo")
mostra_avviso()
pagine.run()
mostra_avviso()
