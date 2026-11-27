"""L'avviso didattico, mostrato in cima a ogni pagina."""
import streamlit as st

TESTO_AVVISO = (
    "**App a solo scopo didattico.** I risultati passati non garantiscono "
    "quelli futuri. Niente di quello che vedi qui è consulenza finanziaria "
    "o un invito a comprare o vendere."
)


def mostra_avviso() -> None:
    st.warning(TESTO_AVVISO, icon="⚠️")
