"""Agente DQN para la partida completa de Generala.

Componentes:
- EntornoVec: muchas partidas en paralelo con NumPy (para entrenar rápido).
- caracteristicas(): convierte un estado en el vector de entrada de la red.
- AgenteDQN: Double DQN con red objetivo, memoria de repetición (replay),
  enmascarado de acciones ilegales y exploración epsilon-greedy.
- JugadorDQN: adaptador para jugar con el motor de la etapa 1 (y en la app).

Acciones: las mismas que el motor (0..30 guardar dados, 32..42 anotar).
Recompensa: puntos anotados / 50. Sin descuento (gamma = 1): el objetivo es
el puntaje total de la partida.
"""

import numpy as np

from .optimo_partida import ES_GENERALA, GEN, PTS
from .red import MLP
from .reglas import N_CATEGORIAS
from .un_turno import DADOS, IDX_DADOS, MAX_TIRADAS, N_DADOS, P, PROB_INICIAL

N_ACCIONES = 43
OFFSET_ANOTAR = 32
ESCALA = 50.0

CUM_P = np.cumsum(P, axis=2).astype(np.float32)          # (31, 252, 252)
CUM_INICIAL = np.cumsum(PROB_INICIAL).astype(np.float32)  # (252,)
BITS = (1 << np.arange(N_CATEGORIAS)).astype(np.int32)

# Cantidad de dados de cada cara (0..5) codificada one-hot: 6 caras x 6 = 36
_cuentas = np.array([[d.count(v) for v in range(1, 7)] for d in DADOS])
DADOS_FEAT = np.zeros((N_DADOS, 36), dtype=np.float32)
for _i in range(N_DADOS):
    for _v in range(6):
        DADOS_FEAT[_i, 6 * _v + _cuentas[_i, _v]] = 1

N_FEAT = 36 + MAX_TIRADAS + N_CATEGORIAS + 1 + N_CATEGORIAS + 1   # 63


def caracteristicas(dados, tirada, libres, g):
    """dados: índices (n,), tirada: 0..2 (n,), libres: bool (n, 11), g: bool (n,).

    Entrada de la red:
      36  dados (cuántos hay de cada cara, one-hot)
       3  número de tirada (one-hot)
      11  categorías libres
       1  Generala ya anotada con 50 (habilita Doble Generala)
      11  puntos que daría anotar AHORA en cada categoría libre (/50)
       1  fracción de la partida que falta
    """
    n = len(dados)
    f = np.empty((n, N_FEAT), dtype=np.float32)
    f[:, :36] = DADOS_FEAT[dados]
    f[:, 36:39] = 0
    f[np.arange(n), 36 + tirada] = 1
    f[:, 39:50] = libres
    f[:, 50] = g
    servida = (tirada == 0).astype(int)
    f[:, 51:62] = PTS[servida, dados, :, g.astype(int)] / ESCALA * libres
    f[:, 62] = libres.sum(axis=1) / N_CATEGORIAS
    return f


def acciones_legales(tirada, libres):
    n = len(tirada)
    m = np.zeros((n, N_ACCIONES), dtype=bool)
    m[:, :31] = (tirada < MAX_TIRADAS - 1)[:, None]
    m[:, OFFSET_ANOTAR:] = libres
    return m


def _muestrear(cum, rng):
    u = rng.random((cum.shape[0], 1), dtype=np.float32)
    return np.minimum((cum < u).sum(axis=1), N_DADOS - 1)


class EntornoVec:
    """B partidas de Generala simultáneas."""

    def __init__(self, B, semilla=0):
        self.B = B
        self.rng = np.random.default_rng(semilla)
        self.dados = np.zeros(B, dtype=np.int64)
        self.tirada = np.zeros(B, dtype=np.int64)
        self.libres = np.ones((B, N_CATEGORIAS), dtype=bool)
        self.g = np.zeros(B, dtype=bool)
        self.total = np.zeros(B)
        self.reiniciar(np.ones(B, dtype=bool))

    def reiniciar(self, cuales):
        n = int(cuales.sum())
        if n == 0:
            return
        self.libres[cuales] = True
        self.g[cuales] = False
        self.total[cuales] = 0
        self.tirada[cuales] = 0
        self.dados[cuales] = _muestrear(np.broadcast_to(CUM_INICIAL, (n, N_DADOS)), self.rng)

    def estado(self):
        return self.dados.copy(), self.tirada.copy(), self.libres.copy(), self.g.copy()

    def paso(self, acciones):
        """Aplica las acciones. Devuelve (recompensa, terminada, totales_finales).
        Las partidas terminadas se reinician solas."""
        r = np.zeros(self.B)
        tirar = acciones < 31
        if tirar.any():
            idx = np.nonzero(tirar)[0]
            cum = CUM_P[acciones[idx], self.dados[idx]]
            self.dados[idx] = _muestrear(cum, self.rng)
            self.tirada[idx] += 1

        anotar = ~tirar
        if anotar.any():
            idx = np.nonzero(anotar)[0]
            c = acciones[idx] - OFFSET_ANOTAR
            servida = (self.tirada[idx] == 0).astype(int)
            pts = PTS[servida, self.dados[idx], c, self.g[idx].astype(int)]
            r[idx] = pts
            self.total[idx] += pts
            self.libres[idx, c] = False
            self.g[idx] |= (c == GEN) & (pts == 50)
            self.tirada[idx] = 0
            self.dados[idx] = _muestrear(np.broadcast_to(CUM_INICIAL, (len(idx), N_DADOS)), self.rng)

        terminada = ~self.libres.any(axis=1)
        totales = self.total[terminada].copy()
        return r, terminada, totales

    def reiniciar_terminadas(self, terminada):
        self.reiniciar(terminada)


class Memoria:
    """Memoria de repetición circular, guardada en forma compacta."""

    def __init__(self, capacidad):
        self.cap = capacidad
        self.n = 0
        self.pos = 0
        z = lambda dt: np.zeros(capacidad, dtype=dt)  # noqa: E731
        self.d, self.t, self.l, self.g = z(np.int16), z(np.int8), z(np.int16), z(bool)
        self.a, self.r, self.fin = z(np.int8), z(np.float32), z(bool)
        self.d2, self.t2, self.l2, self.g2 = z(np.int16), z(np.int8), z(np.int16), z(bool)

    def agregar(self, s, a, r, s2, fin):
        n = len(a)
        idx = (self.pos + np.arange(n)) % self.cap
        self.d[idx], self.t[idx], self.l[idx], self.g[idx] = s[0], s[1], s[2] @ BITS, s[3]
        self.a[idx], self.r[idx], self.fin[idx] = a, r, fin
        self.d2[idx], self.t2[idx], self.l2[idx], self.g2[idx] = s2[0], s2[1], s2[2] @ BITS, s2[3]
        self.pos = (self.pos + n) % self.cap
        self.n = min(self.n + n, self.cap)

    def muestra(self, k, rng):
        i = rng.integers(0, self.n, size=k)
        libres = lambda x: ((x[:, None] >> np.arange(N_CATEGORIAS)) & 1).astype(bool)  # noqa: E731
        s = (self.d[i].astype(np.int64), self.t[i].astype(np.int64), libres(self.l[i]), self.g[i])
        s2 = (self.d2[i].astype(np.int64), self.t2[i].astype(np.int64), libres(self.l2[i]), self.g2[i])
        return s, self.a[i].astype(np.int64), self.r[i], s2, self.fin[i]


def elegir_greedy(red, s):
    q = red.forward(caracteristicas(*s))
    q[~acciones_legales(s[1], s[2])] = -np.inf
    return q.argmax(axis=1), q


class AgenteDQN:
    def __init__(self, ocultas=(256, 256), semilla=0):
        self.online = MLP([N_FEAT, *ocultas, N_ACCIONES], semilla=semilla)
        self.objetivo = MLP([N_FEAT, *ocultas, N_ACCIONES], semilla=semilla)
        self.objetivo.copiar_de(self.online)
        self.rng = np.random.default_rng(semilla + 1)

    def actuar(self, s, epsilon):
        a, _ = elegir_greedy(self.online, s)
        legales = acciones_legales(s[1], s[2])
        aleatoria = (self.rng.random(legales.shape) * legales).argmax(axis=1)
        explorar = self.rng.random(len(a)) < epsilon
        return np.where(explorar, aleatoria, a)

    def aprender(self, memoria, lote, lr, tau):
        s, a, r, s2, fin = memoria.muestra(lote, self.rng)
        f2 = caracteristicas(*s2)
        legal2 = acciones_legales(s2[1], s2[2])
        # Double DQN: la red online elige la acción siguiente, la objetivo la evalúa
        q2_online = self.online.forward(f2)
        q2_online[~legal2] = -np.inf
        a2 = q2_online.argmax(axis=1)
        q2_obj = self.objetivo.forward(f2)[np.arange(lote), a2]
        y = r / ESCALA + np.where(fin, 0.0, q2_obj)

        q = self.online.forward(caracteristicas(*s), guardar=True)
        error = q[np.arange(lote), a] - y
        grad = np.zeros_like(q)
        grad[np.arange(lote), a] = np.clip(error, -1, 1) / lote   # pérdida de Huber
        self.online.paso_adam(self.online.backward(grad), lr)
        self.objetivo.mezclar_de(self.online, tau)
        abs_e = np.abs(error)
        return float(np.mean(np.where(abs_e <= 1, error ** 2 / 2, abs_e - 0.5)))


def evaluar(red, partidas, semilla, B=1000):
    """Puntaje promedio jugando sin exploración (vectorizado)."""
    env = EntornoVec(min(B, partidas), semilla=semilla)
    totales = []
    while len(totales) < partidas:
        a, _ = elegir_greedy(red, env.estado())
        _, fin, tot = env.paso(a)
        totales.extend(tot.tolist())
        env.reiniciar_terminadas(fin)
    return np.array(totales[:partidas])


class JugadorDQN:
    """Usa la red entrenada para jugar con el motor de la etapa 1 (Partida)."""

    nombre = "DQN"

    def __init__(self, red):
        self.red = red

    def valores(self, partida):
        libres = np.zeros((1, N_CATEGORIAS), dtype=bool)
        libres[0, partida.categorias_libres()] = True
        s = (np.array([IDX_DADOS[tuple(partida.dados)]]), np.array([partida.tirada - 1]),
             libres, np.array([partida.generala_anotada_con_50]))
        a, q = elegir_greedy(self.red, s)
        return int(a[0]), q[0] * ESCALA

    def elegir(self, partida):
        return self.valores(partida)[0]
