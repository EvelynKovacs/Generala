"""Problema de UN turno de Generala: qué dados guardar para terminar el turno
con la mayor cantidad de puntos, dado un conjunto de categorías libres.

- Estado: (dados ordenados, tirada). 252 combinaciones de dados x 3 tiradas.
- Acciones: 0..30 = máscara de dados a guardar antes de volver a tirar;
            31 = plantarse y anotar en la mejor categoría libre.
            En la tercera tirada solo se puede plantarse.
- Recompensa: puntos al anotar (con bonus de servida si es en la tirada 1).

Como el problema es chico, además del agente que aprende se calcula la
política óptima EXACTA por programación dinámica (expectimax). Sirve como
referencia para medir cuánto se acerca el agente.
"""

from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial
from collections import Counter

import numpy as np

from .reglas import IDX, puntaje

PLANTARSE = 31
N_ACCIONES = 32
MAX_TIRADAS = 3

# Las 252 combinaciones posibles de 5 dados (multiconjuntos ordenados)
DADOS = [tuple(c) for c in combinations_with_replacement(range(1, 7), 5)]
IDX_DADOS = {d: i for i, d in enumerate(DADOS)}
N_DADOS = len(DADOS)


@lru_cache(maxsize=None)
def distribucion_tirada(n):
    """Resultados posibles (ordenados) de tirar n dados y su probabilidad."""
    if n == 0:
        return ((), 1.0),
    salida = []
    total = 6 ** n
    for combo in combinations_with_replacement(range(1, 7), n):
        perm = factorial(n)
        for c in Counter(combo).values():
            perm //= factorial(c)
        salida.append((combo, perm / total))
    return tuple(salida)


def guardados(dados, mascara):
    return [d for i, d in enumerate(dados) if mascara >> i & 1]


def _construir_transiciones():
    """P[m, i, j] = probabilidad de pasar de los dados i a los dados j
    guardando según la máscara m y tirando el resto."""
    P = np.zeros((31, N_DADOS, N_DADOS))
    for i, dados in enumerate(DADOS):
        for m in range(31):
            g = guardados(dados, m)
            for resultado, prob in distribucion_tirada(5 - len(g)):
                j = IDX_DADOS[tuple(sorted(g + list(resultado)))]
                P[m, i, j] += prob
    return P


P = _construir_transiciones()

# Distribución de la primera tirada de cada turno
PROB_INICIAL = np.zeros(N_DADOS)
for _res, _p in distribucion_tirada(5):
    PROB_INICIAL[IDX_DADOS[_res]] += _p


class Escenario:
    """Conjunto de categorías libres durante el turno."""

    def __init__(self, nombre, libres, generala_anotada_con_50=False):
        self.nombre = nombre
        self.libres = [IDX[c] if isinstance(c, str) else c for c in libres]
        self.generala_anotada_con_50 = generala_anotada_con_50
        # recompensa[t, i] = puntos de plantarse en la tirada t+1 con los dados i
        self.recompensa = np.zeros((MAX_TIRADAS, N_DADOS))
        self.mejor_categoria = np.zeros((MAX_TIRADAS, N_DADOS), dtype=int)
        for t in range(MAX_TIRADAS):
            for i, dados in enumerate(DADOS):
                pts = [(puntaje(dados, c, servida=(t == 0),
                                generala_anotada_con_50=generala_anotada_con_50), c)
                       for c in self.libres]
                self.recompensa[t, i], self.mejor_categoria[t, i] = max(pts)

    def __repr__(self):
        return f"Escenario({self.nombre})"


# ---------------------------------------------------------------- óptimo exacto
def resolver_optimo(esc):
    """Q*[t, i, a] y V*[t, i] por programación dinámica hacia atrás."""
    Q = np.full((MAX_TIRADAS, N_DADOS, N_ACCIONES), -np.inf)
    V = np.zeros((MAX_TIRADAS, N_DADOS))
    for t in reversed(range(MAX_TIRADAS)):
        Q[t, :, PLANTARSE] = esc.recompensa[t]
        if t < MAX_TIRADAS - 1:
            Q[t, :, :31] = (P @ V[t + 1]).T          # (252, 31)
        V[t] = Q[t].max(axis=1)
    return Q, V


def valor_esperado(esc, politica):
    """Puntaje esperado EXACTO de una política.

    `politica[t, i]` es una acción (0..31). También puede ser una función
    (t, i) -> (accion, puntos_si_planta) para jugadores que eligen la
    categoría por su cuenta.
    """
    V = np.zeros((MAX_TIRADAS, N_DADOS))
    for t in reversed(range(MAX_TIRADAS)):
        for i in range(N_DADOS):
            if callable(politica):
                a, pts = politica(t, i)
            else:
                a, pts = int(politica[t, i]), esc.recompensa[t, i]
            if a == PLANTARSE or t == MAX_TIRADAS - 1:
                V[t, i] = pts
            else:
                V[t, i] = P[a, i] @ V[t + 1]
    return float(PROB_INICIAL @ V[0]), V


def visitas(politica, esc):
    """Probabilidad de que un turno pase por cada estado siguiendo `politica`."""
    d = np.zeros((MAX_TIRADAS, N_DADOS))
    d[0] = PROB_INICIAL
    for t in range(MAX_TIRADAS - 1):
        for i in np.nonzero(d[t])[0]:
            a = int(politica[t, i])
            if a != PLANTARSE:
                d[t + 1] += d[t, i] * P[a, i]
    return d


def coincidencia(politica, Q_opt, pesos):
    """% de decisiones (ponderadas por frecuencia) donde la política elige
    una acción tan buena como la óptima. Varias máscaras pueden ser
    equivalentes (p. ej. guardar uno u otro de dos dados iguales)."""
    ok = tot = 0.0
    for t in range(MAX_TIRADAS - 1):     # en la tirada 3 no hay decisión
        for i in range(N_DADOS):
            w = pesos[t, i]
            if w == 0:
                continue
            a = int(politica[t, i])
            ok += w * (Q_opt[t, i, a] >= Q_opt[t, i].max() - 1e-9)
            tot += w
    return 100 * ok / tot


# ------------------------------------------------------------------- Q-learning
class AgenteQLearning:
    """Q-learning tabular para un turno. Sin descuento (episodio de ≤3 pasos)."""

    def __init__(self, esc, semilla=0, eps_inicial=1.0, eps_final=0.05, alpha_exp=1.0):
        """alpha = 1 / visitas**alpha_exp. Con 1.0 es el promedio simple de lo
        observado; valores menores (0.6-0.8) olvidan más rápido las primeras
        estimaciones, que son malas porque el resto de la tabla todavía no
        aprendió."""
        self.esc = esc
        self.alpha_exp = alpha_exp
        self.rng = np.random.default_rng(semilla)
        self.Q = np.zeros((MAX_TIRADAS, N_DADOS, N_ACCIONES))
        self.Q[MAX_TIRADAS - 1, :, :31] = -np.inf     # en la tirada 3 solo se planta
        self.visitas = np.zeros_like(self.Q)
        self.eps_inicial, self.eps_final = eps_inicial, eps_final

    def politica(self):
        return self.Q.argmax(axis=2)

    def _tirar(self, g):
        nuevos = self.rng.integers(1, 7, size=5 - len(g)).tolist()
        return IDX_DADOS[tuple(sorted(g + nuevos))]

    def entrenar(self, episodios, epsilon_frac=0.8, callback=None, cada=None):
        """epsilon baja linealmente durante `epsilon_frac` del entrenamiento."""
        for ep in range(episodios):
            eps = max(self.eps_final,
                      self.eps_inicial - (self.eps_inicial - self.eps_final)
                      * ep / (epsilon_frac * episodios))
            i = self._tirar([])
            t = 0
            while True:
                if t == MAX_TIRADAS - 1:
                    a = PLANTARSE
                elif self.rng.random() < eps:
                    a = int(self.rng.integers(N_ACCIONES))
                else:
                    a = int(self.Q[t, i].argmax())

                self.visitas[t, i, a] += 1
                alpha = 1.0 / self.visitas[t, i, a] ** self.alpha_exp

                if a == PLANTARSE:
                    objetivo = self.esc.recompensa[t, i]
                    self.Q[t, i, a] += alpha * (objetivo - self.Q[t, i, a])
                    break
                j = self._tirar(guardados(DADOS[i], a))
                objetivo = self.Q[t + 1, j].max()
                self.Q[t, i, a] += alpha * (objetivo - self.Q[t, i, a])
                i, t = j, t + 1

            if callback and cada and (ep + 1) % cada == 0:
                callback(ep + 1, self)
        return self


# ------------------------------------------------------- jugador por reglas
class _PartidaFicticia:
    """Adaptador mínimo para que JugadorReglas juegue un turno aislado."""

    def __init__(self, esc, dados, tirada):
        self.dados = list(dados)
        self.tirada = tirada
        self._esc = esc
        self.generala_anotada_con_50 = esc.generala_anotada_con_50

    def categorias_libres(self):
        return list(self._esc.libres)

    def puntaje_si_anoto(self, c):
        return puntaje(self.dados, c, servida=(self.tirada == 1),
                       generala_anotada_con_50=self.generala_anotada_con_50)


def politica_de_jugador(jugador, esc):
    """Convierte un jugador del juego completo en política de un turno."""
    from .juego import OFFSET_ANOTAR

    def pol(t, i):
        p = _PartidaFicticia(esc, DADOS[i], t + 1)
        a = jugador.elegir(p)
        if a >= OFFSET_ANOTAR:
            return PLANTARSE, p.puntaje_si_anoto(a - OFFSET_ANOTAR)
        return a, 0.0
    return pol


def tabla_de_jugador(jugador, esc):
    pol = politica_de_jugador(jugador, esc)
    return np.array([[pol(t, i)[0] for i in range(N_DADOS)] for t in range(MAX_TIRADAS)])
