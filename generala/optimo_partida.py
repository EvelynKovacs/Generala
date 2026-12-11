"""Solución EXACTA de la partida completa de Generala (un jugador, maximizar
el puntaje esperado).

Por qué se puede calcular: en esta variante no hay bonus por los números,
así que el puntaje de lo que resta de la partida depende solamente de
(a) qué categorías siguen libres y (b) si la Generala ya se anotó con 50
(eso habilita la Doble Generala). Son 2^11 x 2 = 4.096 situaciones entre
turnos. Para cada una se resuelve un turno por programación dinámica, donde
anotar en la categoría c vale: puntos(c) + valor futuro sin c.

Se recorren las situaciones de menos a más categorías libres, de modo que el
valor futuro ya está calculado cuando se lo necesita (inducción hacia atrás).

Sirve como techo para medir al agente DQN. El agente NO usa esta tabla.
"""

from pathlib import Path

import numpy as np

from .reglas import IDX, N_CATEGORIAS, puntaje
from .un_turno import DADOS, IDX_DADOS, MAX_TIRADAS, N_DADOS, P, PROB_INICIAL

GEN = IDX["Generala"]
N_MASCARAS = 1 << N_CATEGORIAS
TODAS = N_MASCARAS - 1
OFFSET_ANOTAR = 32

# PTS[s, i, c, g]: puntos de anotar los dados i en la categoría c,
# s = 1 si es servida (primera tirada), g = 1 si la Generala ya vale 50.
PTS = np.zeros((2, N_DADOS, N_CATEGORIAS, 2), dtype=np.float64)
for _s in (0, 1):
    for _i, _d in enumerate(DADOS):
        for _c in range(N_CATEGORIAS):
            for _g in (0, 1):
                PTS[_s, _i, _c, _g] = puntaje(_d, _c, servida=bool(_s),
                                              generala_anotada_con_50=bool(_g))

ES_GENERALA = np.array([len(set(d)) == 1 for d in DADOS])

# Desempate del jugador miope cuando varias categorías dan los mismos puntos
# (sobre todo al tachar): mismo orden que el jugador por reglas.
_ORDEN_TACHAR = ["Doble Generala", "1", "Generala", "2", "Escalera", "3",
                 "Poker", "Full", "4", "5", "6"]
DESEMPATE = np.zeros(N_CATEGORIAS)
for _r, _n in enumerate(_ORDEN_TACHAR):
    DESEMPATE[IDX[_n]] = 1e-6 * (N_CATEGORIAS - _r)


def _orden_por_libres():
    return sorted(range(1, N_MASCARAS), key=lambda m: bin(m).count("1"))


def resolver(miope=False):
    """Devuelve (V, POL).

    V[mascara, g]: puntaje esperado de lo que resta con esas categorías libres.
    POL[mascara, g, t, i]: mejor acción en la tirada t+1 con los dados i
        (0..30 = máscara de dados a guardar, 32+c = anotar en c).

    miope=True ignora el futuro: cada turno maximiza solo los puntos del turno
    (es lo que hace el agente de la etapa 2 aplicado a la partida).
    """
    V = np.zeros((N_MASCARAS, 2))
    POL = np.zeros((N_MASCARAS, 2, MAX_TIRADAS, N_DADOS), dtype=np.int8)

    for mascara in _orden_por_libres():
        libres = [c for c in range(N_CATEGORIAS) if mascara >> c & 1]
        for g in (0, 1):
            if g == 1 and mascara >> GEN & 1:
                continue      # imposible: Generala libre y a la vez anotada con 50
            cand = np.full((MAX_TIRADAS, N_DADOS, N_CATEGORIAS), -np.inf)
            for c in libres:
                resto = mascara & ~(1 << c)
                if miope:
                    futuro = DESEMPATE[c]
                elif c == GEN and g == 0:
                    futuro = np.where(ES_GENERALA, V[resto, 1], V[resto, 0])
                else:
                    futuro = V[resto, g]
                for t in range(MAX_TIRADAS):
                    cand[t, :, c] = PTS[int(t == 0), :, c, g] + futuro
            R = cand.max(axis=2)
            mejor_c = cand.argmax(axis=2)

            v_sig = R[MAX_TIRADAS - 1]
            POL[mascara, g, MAX_TIRADAS - 1] = OFFSET_ANOTAR + mejor_c[MAX_TIRADAS - 1]
            for t in reversed(range(MAX_TIRADAS - 1)):
                seguir = P @ v_sig                       # (31, 252)
                mejor_seguir = seguir.max(axis=0)
                plantarse = R[t] >= mejor_seguir - 1e-12
                POL[mascara, g, t] = np.where(plantarse, OFFSET_ANOTAR + mejor_c[t],
                                              seguir.argmax(axis=0))
                v_sig = np.where(plantarse, R[t], mejor_seguir)
            V[mascara, g] = PROB_INICIAL @ v_sig
    return V, POL


def q_turno(V, mascara, g):
    """Q exacta de cada acción en un turno con esas categorías libres:
    Q[t, i, a] = puntaje esperado del resto de la partida si en la tirada t+1,
    con los dados i, se hace la acción a y después se juega óptimo.
    Las acciones ilegales quedan en -inf."""
    Q = np.full((MAX_TIRADAS, N_DADOS, 43), -np.inf)
    for c in range(N_CATEGORIAS):
        if not mascara >> c & 1:
            continue
        resto = mascara & ~(1 << c)
        if c == GEN and g == 0:
            futuro = np.where(ES_GENERALA, V[resto, 1], V[resto, 0])
        else:
            futuro = V[resto, g]
        for t in range(MAX_TIRADAS):
            Q[t, :, OFFSET_ANOTAR + c] = PTS[int(t == 0), :, c, g] + futuro
    v_sig = Q[MAX_TIRADAS - 1].max(axis=1)
    for t in reversed(range(MAX_TIRADAS - 1)):
        Q[t, :, :31] = (P @ v_sig).T
        v_sig = Q[t].max(axis=1)
    return Q


def mascara_libres(partida):
    return sum(1 << c for c in partida.categorias_libres())


class JugadorTabla:
    """Juega siguiendo una tabla POL (óptima o miope)."""

    def __init__(self, POL, nombre):
        self.POL = POL
        self.nombre = nombre

    def elegir(self, partida):
        g = int(partida.generala_anotada_con_50)
        i = IDX_DADOS[tuple(partida.dados)]
        return int(self.POL[mascara_libres(partida), g, partida.tirada - 1, i])


def cargar_o_resolver(ruta, miope=False):
    ruta = Path(ruta)
    if ruta.exists():
        datos = np.load(ruta)
        return datos["V"], datos["POL"]
    V, POL = resolver(miope=miope)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, V=V, POL=POL)
    return V, POL
