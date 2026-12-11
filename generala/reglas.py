"""Reglas y puntajes de la Generala.

Variante usada (se documenta en el informe):
- 5 dados, hasta 3 tiradas por turno, 11 turnos por partida.
- Categorías numéricas (1 a 6): suma de los dados de ese número.
- Escalera: 1-2-3-4-5 o 2-3-4-5-6 -> 20 puntos (25 si es servida).
- Full: tres iguales + dos iguales -> 30 (35 servido).
- Póker: cuatro iguales -> 40 (45 servido).
- Generala: cinco iguales -> 50 (servida también 50; no gana la partida
  automáticamente, para que la partida dure siempre 11 turnos).
- Doble Generala: cinco iguales con la Generala ya anotada con 50 -> 100.
- "Servida" = lograda en la primera tirada del turno.
- Cada turno se anota obligatoriamente en una categoría libre; si la jugada
  no la cumple, esa categoría se "tacha" con 0.
"""

from collections import Counter

CATEGORIAS = [
    "1", "2", "3", "4", "5", "6",
    "Escalera", "Full", "Poker", "Generala", "Doble Generala",
]
N_CATEGORIAS = len(CATEGORIAS)
IDX = {nombre: i for i, nombre in enumerate(CATEGORIAS)}

ESCALERAS = ({1, 2, 3, 4, 5}, {2, 3, 4, 5, 6})


def es_escalera(dados):
    return set(dados) in ESCALERAS and len(set(dados)) == 5


def es_full(dados):
    return sorted(Counter(dados).values()) == [2, 3]


def es_poker(dados):
    return max(Counter(dados).values()) >= 4


def es_generala(dados):
    return len(set(dados)) == 1


def puntaje(dados, categoria, servida=False, generala_anotada_con_50=False):
    """Puntos que vale anotar `dados` en `categoria` (índice o nombre).

    Devuelve 0 si la jugada no cumple la categoría (equivale a tacharla).
    """
    if isinstance(categoria, str):
        categoria = IDX[categoria]
    dados = list(dados)

    if categoria <= 5:  # números 1..6
        valor = categoria + 1
        return valor * dados.count(valor)

    nombre = CATEGORIAS[categoria]
    bonus = 5 if servida else 0
    if nombre == "Escalera":
        return 20 + bonus if es_escalera(dados) else 0
    if nombre == "Full":
        return 30 + bonus if es_full(dados) else 0
    if nombre == "Poker":
        return 40 + bonus if es_poker(dados) else 0
    if nombre == "Generala":
        return 50 if es_generala(dados) else 0
    if nombre == "Doble Generala":
        return 100 if es_generala(dados) and generala_anotada_con_50 else 0
    raise ValueError(f"Categoría desconocida: {categoria}")
