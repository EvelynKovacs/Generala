"""Jugadores de referencia contra los que se compara al agente."""

from collections import Counter

import numpy as np

from .juego import MAX_TIRADAS, OFFSET_ANOTAR, accion_anotar
from .reglas import IDX, es_escalera, es_full, es_generala, es_poker


class JugadorAleatorio:
    """Elige cualquier acción legal con igual probabilidad. Piso de rendimiento."""

    nombre = "Aleatorio"

    def __init__(self, semilla=None):
        self.rng = np.random.default_rng(semilla)

    def elegir(self, partida):
        return int(self.rng.choice(partida.acciones_legales()))


# Orden en que se tacha (anota 0) cuando ninguna categoría libre suma puntos:
# primero lo que menos se espera perder.
ORDEN_TACHAR = ["Doble Generala", "1", "Generala", "2", "Escalera", "3",
                "Poker", "Full", "4", "5", "6"]


class JugadorReglas:
    """Juega como una persona con reglas simples y razonables.

    - Anota enseguida si sale una jugada mayor (Generala, Póker, Full,
      Escalera) y esa categoría está libre.
    - Si tiene 4 dados en escalera y la Escalera está libre, va por ella.
    - Si tiene dos pares y el Full está libre, guarda los dos pares.
    - Si no, guarda los dados del valor más repetido (desempata por el mayor).
    - Al anotar, elige la categoría libre que más puntos da; si todas dan 0,
      tacha según ORDEN_TACHAR.
    """

    nombre = "Reglas"

    def elegir(self, partida):
        dados = partida.dados
        libres = {c for c in partida.categorias_libres()}

        jugada_mayor = self._jugada_mayor_lograda(partida, libres)
        if jugada_mayor is not None:
            return accion_anotar(jugada_mayor)

        if partida.tirada < MAX_TIRADAS:
            mascara = self._que_guardar(dados, libres)
            if mascara != 31:          # 31 = quiere los 5 dados: no hay nada que tirar
                return mascara

        return self._mejor_anotacion(partida, libres)

    # ----------------------------------------------------------------------
    def _jugada_mayor_lograda(self, partida, libres):
        d = partida.dados
        candidatas = [
            ("Doble Generala", es_generala(d) and partida.generala_anotada_con_50),
            ("Generala", es_generala(d)),
            ("Poker", es_poker(d)),
            ("Full", es_full(d)),
            ("Escalera", es_escalera(d)),
        ]
        for nombre, lograda in candidatas:
            if lograda and IDX[nombre] in libres:
                return IDX[nombre]
        return None

    def _que_guardar(self, dados, libres):
        conteo = Counter(dados)

        if IDX["Escalera"] in libres:
            for objetivo in ({1, 2, 3, 4, 5}, {2, 3, 4, 5, 6}):
                presentes = objetivo & set(dados)
                if len(presentes) == 4:
                    return self._mascara_de_valores(dados, sorted(presentes))

        pares = [v for v, n in conteo.items() if n == 2]
        if IDX["Full"] in libres and len(pares) == 2:
            return self._mascara_de_valores(dados, pares * 2)

        valor, _ = max(conteo.items(), key=lambda kv: (kv[1], kv[0]))
        return self._mascara_de_valores(dados, [valor] * conteo[valor])

    @staticmethod
    def _mascara_de_valores(dados, valores):
        """Máscara que guarda una copia de cada valor pedido (con repeticiones)."""
        pendientes = Counter(valores)
        mascara = 0
        for i, d in enumerate(dados):
            if pendientes[d] > 0:
                mascara |= 1 << i
                pendientes[d] -= 1
        return mascara

    def _mejor_anotacion(self, partida, libres):
        puntos = {c: partida.puntaje_si_anoto(c) for c in libres}
        mejor = max(puntos, key=lambda c: puntos[c])
        if puntos[mejor] > 0:
            return OFFSET_ANOTAR + mejor
        for nombre in ORDEN_TACHAR:
            if IDX[nombre] in libres:
                return OFFSET_ANOTAR + IDX[nombre]
        raise RuntimeError("No hay categorías libres")
