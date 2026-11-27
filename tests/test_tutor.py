"""Test del tutor AI. NON chiamano davvero l'AI: usano un client finto (niente costi)."""
import anthropic
import httpx2
import pandas as pd
import pytest

from tutor.ai_tutor import MODELLO, TutorErrore, prepara_richiesta, spiega, trova_chiave


class _StreamFinto:
    def __init__(self, pezzi, stop_reason):
        self.text_stream = iter(pezzi)
        self._stop = stop_reason

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_final_message(self):
        return type("Messaggio", (), {"stop_reason": self._stop})()


class ClientFinto:
    """Si comporta come anthropic.Anthropic() quanto basta, e si ricorda cosa gli chiediamo."""

    def __init__(self, pezzi=("Ciao", " Francesco"), stop_reason="end_turn", errore=None):
        self.richieste = []
        self._pezzi, self._stop, self._errore = pezzi, stop_reason, errore
        self.beta = self
        self.messages = self

    def stream(self, **parametri):
        self.richieste.append(parametri)
        if self._errore:
            raise self._errore
        return _StreamFinto(self._pezzi, self._stop)


def metriche_esempio():
    return pd.DataFrame({"Strategia": [0.08, 0.61, -0.20], "Compra e tieni": [0.10, 0.62, -0.52]},
                        index=["Rendimento annuo (CAGR)", "Sharpe ratio", "Max drawdown"])


def test_prepara_richiesta_contiene_contesto_e_metriche_leggibili():
    testo = prepara_richiesta({"Titolo": "SPY", "Strategia": "Medie mobili"}, metriche_esempio())
    assert "- Titolo: SPY" in testo
    assert "| Sharpe ratio | 0.61 | 0.62 |" in testo
    assert "| Max drawdown | -20.0% | -52.0% |" in testo


def test_prepara_richiesta_senza_metriche():
    assert "Metriche" not in prepara_richiesta({"Titolo": "SPY"})


def test_spiega_restituisce_il_testo_a_pezzi_e_usa_il_modello_giusto():
    client = ClientFinto()
    assert "".join(spiega("risultati", "chiave-finta", client)) == "Ciao Francesco"
    richiesta = client.richieste[0]
    assert richiesta["model"] == MODELLO
    assert "risultati" in richiesta["messages"][0]["content"]
    assert "consigli di investimento" in richiesta["system"]


def test_spiega_avvisa_se_il_tutor_rifiuta():
    testo = "".join(spiega("x", "k", ClientFinto(pezzi=(), stop_reason="refusal")))
    assert "non ha potuto rispondere" in testo


def test_chiave_sbagliata_da_un_messaggio_chiaro():
    risposta = httpx2.Response(401, request=httpx2.Request("POST", "https://api.anthropic.com"))
    errore = anthropic.AuthenticationError("chiave non valida", response=risposta, body=None)
    with pytest.raises(TutorErrore, match="chiave API non è valida"):
        list(spiega("x", "k", ClientFinto(errore=errore)))


def test_trova_chiave_dalla_variabile_d_ambiente(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-prova")
    assert trova_chiave()  # dal secrets.toml (se c'è) oppure dalla variabile d'ambiente
