"""Libreria di strategie. Ogni strategia trasforma i prezzi in un 'segnale'.

Il segnale è una serie di numeri, uno per giorno:
    1 = voglio essere investito (long)
    0 = voglio stare fuori (liquidità)

Per aggiungere una strategia: crea il file, poi aggiungila al dizionario qui sotto.
"""
from strategies.bollinger import BollingerMeanReversion
from strategies.breakout import Breakout
from strategies.momentum import Momentum
from strategies.moving_average import MovingAverageCrossover
from strategies.rsi import RSIMeanReversion

STRATEGIE = {
    s.nome: s
    for s in [MovingAverageCrossover, Momentum, RSIMeanReversion, BollingerMeanReversion, Breakout]
}
