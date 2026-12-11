"""Motor de una partida de Generala de un jugador.

Está pensado para usarse igual por los jugadores de referencia y, más
adelante, como entorno de aprendizaje por refuerzo.

Acciones (enteros):
- 0..30  -> volver a tirar: la acción es una máscara de 5 bits que indica qué
            dados se GUARDAN (bit i = dado i, con los dados ordenados).
            31 (guardar todos) no se permite porque gastaría una tirada sin
            cambiar nada.
- 32..42 -> anotar en la categoría (acción - 32).
"""

import numpy as np

from .reglas import CATEGORIAS, IDX, N_CATEGORIAS, puntaje

N_ACCIONES_TIRAR = 31          # máscaras 0..30
OFFSET_ANOTAR = 32
N_ACCIONES = OFFSET_ANOTAR + N_CATEGORIAS   # 43
MAX_TIRADAS = 3
N_TURNOS = N_CATEGORIAS


def accion_guardar(mascara):
    return int(mascara)


def accion_anotar(categoria):
    if isinstance(categoria, str):
        categoria = IDX[categoria]
    return OFFSET_ANOTAR + int(categoria)


def describir_accion(accion, dados):
    if accion >= OFFSET_ANOTAR:
        return f"anotar en {CATEGORIAS[accion - OFFSET_ANOTAR]}"
    guardados = [d for i, d in enumerate(dados) if accion >> i & 1]
    return f"guardar {guardados if guardados else 'ninguno'} y tirar el resto"


class Partida:
    def __init__(self, semilla=None):
        self.rng = np.random.default_rng(semilla)
        self.reiniciar()

    # ------------------------------------------------------------------ estado
    def reiniciar(self):
        self.planilla = [None] * N_CATEGORIAS   # None = libre
        self.turno = 1
        self.terminada = False
        self._nuevo_turno()
        return self.estado()

    def _nuevo_turno(self):
        self.tirada = 1
        self.dados = self._tirar(5)

    def _tirar(self, n):
        return sorted(self.rng.integers(1, 7, size=n).tolist())

    def estado(self):
        return {
            "dados": tuple(self.dados),
            "tirada": self.tirada,
            "planilla": tuple(self.planilla),
            "turno": self.turno,
        }

    @property
    def total(self):
        return sum(p for p in self.planilla if p is not None)

    @property
    def generala_anotada_con_50(self):
        return self.planilla[IDX["Generala"]] == 50

    def categorias_libres(self):
        return [i for i, p in enumerate(self.planilla) if p is None]

    # --------------------------------------------------------------- acciones
    def acciones_legales(self):
        if self.terminada:
            return []
        acciones = [OFFSET_ANOTAR + c for c in self.categorias_libres()]
        if self.tirada < MAX_TIRADAS:
            acciones = list(range(N_ACCIONES_TIRAR)) + acciones
        return acciones

    def puntaje_si_anoto(self, categoria):
        return puntaje(
            self.dados, categoria,
            servida=(self.tirada == 1),
            generala_anotada_con_50=self.generala_anotada_con_50,
        )

    def paso(self, accion):
        """Aplica una acción. Devuelve (recompensa, terminada)."""
        if accion not in self.acciones_legales():
            raise ValueError(f"Acción ilegal {accion} en estado {self.estado()}")

        if accion < OFFSET_ANOTAR:
            guardados = [d for i, d in enumerate(self.dados) if accion >> i & 1]
            nuevos = self._tirar(5 - len(guardados))
            self.dados = sorted(guardados + nuevos)
            self.tirada += 1
            return 0, False

        categoria = accion - OFFSET_ANOTAR
        puntos = self.puntaje_si_anoto(categoria)
        self.planilla[categoria] = puntos
        if self.turno == N_TURNOS:
            self.terminada = True
        else:
            self.turno += 1
            self._nuevo_turno()
        return puntos, self.terminada


def jugar_partida(jugador, semilla=None):
    """Juega una partida completa con `jugador` y devuelve la planilla final."""
    partida = Partida(semilla)
    while not partida.terminada:
        partida.paso(jugador.elegir(partida))
    return partida
