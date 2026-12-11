"""Etapa 3: evalúa el agente DQN contra los demás jugadores en la partida completa.

Todos juegan las MISMAS 10.000 partidas (mismas semillas que en la etapa 1), así
las diferencias se deben a las decisiones y no a la suerte de los dados.

Jugadores:
  Aleatorio  acciones legales al azar
  Reglas     heurística humana (etapa 1)
  Miope      maximiza los puntos de cada turno, sin pensar en el resto (etapa 2)
  DQN        el agente entrenado (etapa 3)
  Óptimo     solución exacta por programación dinámica (techo teórico)

Uso:  python scripts/evaluar_partida.py [--partidas 10000]
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generala import CATEGORIAS, JugadorAleatorio, JugadorReglas, Partida  # noqa: E402
from generala.dqn import JugadorDQN  # noqa: E402
from generala.juego import OFFSET_ANOTAR, describir_accion  # noqa: E402
from generala.optimo_partida import (  # noqa: E402
    TODAS, JugadorTabla, cargar_o_resolver, mascara_libres, q_turno,
)
from generala.red import MLP  # noqa: E402
from generala.un_turno import IDX_DADOS  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "resultados"
COLORES = {"Aleatorio": "#9aa5b1", "Reglas": "#e07b39", "Miope": "#8e6bbf",
           "DQN": "#2f6fdb", "Óptimo": "#1b9e5a"}


def jugar(jugador, n, semilla_base=1_000_000):
    totales = np.zeros(n)
    planillas = np.zeros((n, len(CATEGORIAS)))
    for k in range(n):
        p = Partida(semilla=semilla_base + k)
        while not p.terminada:
            p.paso(jugador.elegir(p))
        totales[k] = p.total
        planillas[k] = p.planilla
    return totales, planillas


class CacheQ:
    def __init__(self, V):
        self.V, self.c = V, {}

    def __call__(self, mascara, g):
        if (mascara, g) not in self.c:
            self.c[(mascara, g)] = q_turno(self.V, mascara, g)
        return self.c[(mascara, g)]


def analizar_decisiones(dqn, miope, qexacta, n, semilla_base=2_000_000):
    """Recorre partidas jugadas por el DQN y compara cada decisión con la óptima."""
    stats = {"guardar": [0, 0, 0.0], "anotar": [0, 0, 0.0]}   # total, óptimas, pérdida
    ejemplos = []
    for k in range(n):
        p = Partida(semilla=semilla_base + k)
        while not p.terminada:
            mascara, g = mascara_libres(p), int(p.generala_anotada_con_50)
            t, i = p.tirada - 1, IDX_DADOS[tuple(p.dados)]
            Q = qexacta(mascara, g)[t, i]
            a_dqn, a_mio = dqn.elegir(p), miope.elegir(p)
            tipo = "anotar" if a_dqn >= OFFSET_ANOTAR else "guardar"
            perdida = Q.max() - Q[a_dqn]
            st = stats[tipo]
            st[0] += 1
            st[1] += perdida < 1e-6
            st[2] += perdida
            ganancia = Q[a_dqn] - Q[a_mio]
            if ganancia > 0.5 and perdida < 1e-6:
                ejemplos.append({
                    "turno": p.turno, "tirada": p.tirada,
                    "dados": " ".join(map(str, p.dados)),
                    "libres": ", ".join(CATEGORIAS[c] for c in p.categorias_libres()),
                    "miope_hace": describir_accion(a_mio, p.dados),
                    "dqn_hace": describir_accion(a_dqn, p.dados),
                    "pts_esperados_miope": round(Q[a_mio], 1),
                    "pts_esperados_dqn": round(Q[a_dqn], 1),
                    "ganancia": round(ganancia, 2),
                })
            p.paso(a_dqn)
    return stats, ejemplos


def grafico_curva(ruta_csv, medias, ruta_png):
    filas = list(csv.DictReader(open(ruta_csv)))
    x = np.array([int(f["partidas"]) for f in filas]) / 1000
    y = np.array([float(f["puntaje_evaluacion"]) for f in filas])
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(x, y, color=COLORES["DQN"], linewidth=2.2, label="DQN (evaluación sin exploración)")
    for nombre, estilo in [("Óptimo", "--"), ("Miope", ":"), ("Reglas", ":"), ("Aleatorio", ":")]:
        ax.axhline(medias[nombre], color=COLORES[nombre], linestyle=estilo, linewidth=1.4,
                   label=f"{nombre} ({medias[nombre]:.1f})")
    ax.set_xlabel("Partidas de entrenamiento (miles)")
    ax.set_ylabel("Puntaje promedio por partida")
    ax.set_title("Aprendizaje del agente DQN en la partida completa")
    ax.set_ylim(0, 175)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)


def grafico_comparacion(resumen, ruta_png):
    nombres = list(resumen)
    medias = [resumen[n]["media"] for n in nombres]
    ics = [resumen[n]["ic"] for n in nombres]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    barras = ax.bar(nombres, medias, yerr=ics, capsize=4,
                    color=[COLORES[n] for n in nombres])
    for b, m in zip(barras, medias):
        ax.text(b.get_x() + b.get_width() / 2, m + 4, f"{m:.1f}", ha="center", fontsize=10)
    ax.set_ylabel("Puntaje promedio (IC 95%)")
    ax.set_title("Puntaje en las mismas 10.000 partidas")
    ax.set_ylim(0, 185)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)


def grafico_categorias(planillas, ruta_png):
    quienes = ["Reglas", "Miope", "DQN", "Óptimo"]
    y = np.arange(len(CATEGORIAS))
    h = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for k, nombre in enumerate(quienes):
        ax.barh(y + (k - 1.5) * h, planillas[nombre].mean(axis=0), height=h,
                color=COLORES[nombre], label=nombre)
    ax.set_yticks(y, CATEGORIAS)
    ax.invert_yaxis()
    ax.set_xlabel("Puntos promedio por partida en la categoría")
    ax.set_title("De dónde salen los puntos de cada jugador")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--partidas", type=int, default=10_000)
    pa.add_argument("--partidas-analisis", type=int, default=2_000)
    pa.add_argument("--pesos", default=str(RES / "dqn_pesos.npz"))
    pa.add_argument("--curva", default=str(RES / "partida_curva.csv"))
    pa.add_argument("--salida", default=str(RES))
    args = pa.parse_args()
    global OUT
    OUT = Path(args.salida)
    OUT.mkdir(parents=True, exist_ok=True)

    V, POL = cargar_o_resolver(RES / "optimo_partida.npz")
    _, POLm = cargar_o_resolver(RES / "miope_partida.npz", miope=True)
    red = MLP.cargar(args.pesos)
    jugadores = [JugadorAleatorio(semilla=0), JugadorReglas(), JugadorTabla(POLm, "Miope"),
                 JugadorDQN(red), JugadorTabla(POL, "Óptimo")]

    resumen, planillas = {}, {}
    print(f"Valor exacto del juego óptimo: {V[TODAS, 0]:.2f}\n")
    for j in jugadores:
        tot, pl = jugar(j, args.partidas)
        ic = 1.96 * tot.std() / np.sqrt(len(tot))
        resumen[j.nombre] = {"media": tot.mean(), "ic": ic, "desvio": tot.std(),
                             "mediana": np.median(tot), "p10": np.percentile(tot, 10),
                             "p90": np.percentile(tot, 90), "maximo": tot.max(),
                             "pct_optimo": 100 * tot.mean() / V[TODAS, 0]}
        planillas[j.nombre] = pl
        print(f"  {j.nombre:9s} {tot.mean():6.1f} ± {ic:.1f}   ({resumen[j.nombre]['pct_optimo']:5.1f}% del óptimo)")

    # comparación pareada DQN vs cada uno (mismas partidas)
    print()
    with open(OUT / "partida_resumen.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["media", "ic", "desvio", "mediana", "p10", "p90", "maximo", "pct_optimo"]
        w.writerow(["jugador"] + cols)
        for n, r in resumen.items():
            w.writerow([n] + [round(float(r[c]), 2) for c in cols])

    with open(OUT / "partida_categorias.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["categoria"] + [f"{n}_promedio" for n in planillas] + [f"{n}_%lograda" for n in planillas])
        for c, cat in enumerate(CATEGORIAS):
            w.writerow([cat] + [round(pl[:, c].mean(), 2) for pl in planillas.values()]
                       + [round(100 * (pl[:, c] > 0).mean(), 1) for pl in planillas.values()])

    print(f"{'categoría':15s}" + "".join(f"{n:>11s}" for n in ["Reglas", "Miope", "DQN", "Óptimo"]))
    for c, cat in enumerate(CATEGORIAS):
        print(f"{cat:15s}" + "".join(f"{planillas[n][:, c].mean():11.1f}" for n in ["Reglas", "Miope", "DQN", "Óptimo"]))

    # análisis de decisiones del DQN contra la Q exacta
    qexacta = CacheQ(V)
    stats, ejemplos = analizar_decisiones(jugadores[3], jugadores[2], qexacta, args.partidas_analisis)
    print("\nDecisiones del DQN comparadas con la óptima "
          f"({args.partidas_analisis} partidas):")
    with open(OUT / "partida_decisiones.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tipo", "decisiones", "%_optimas", "perdida_media_pts"])
        for tipo, (n, ok, perd) in stats.items():
            w.writerow([tipo, n, round(100 * ok / n, 1), round(perd / n, 3)])
            print(f"  {tipo:8s} {n:7d} decisiones, {100 * ok / n:5.1f}% óptimas, "
                  f"pérdida media {perd / n:.3f} pts")

    # ejemplos: agrupar por (tirada, dados, decisiones) y quedarse con los más frecuentes
    claves = Counter((e["tirada"], e["dados"], e["miope_hace"], e["dqn_hace"]) for e in ejemplos)
    vistos, elegidos = set(), []
    for e in sorted(ejemplos, key=lambda e: (-claves[(e["tirada"], e["dados"], e["miope_hace"], e["dqn_hace"])], -e["ganancia"])):
        k = (e["tirada"], e["dados"], e["miope_hace"], e["dqn_hace"])
        if k not in vistos:
            vistos.add(k)
            elegidos.append({**e, "veces": claves[k]})
        if len(elegidos) == 12:
            break
    with open(OUT / "partida_jugadas_a_futuro.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(elegidos[0]) if elegidos else ["sin_datos"])
        w.writeheader()
        w.writerows(elegidos)
    print(f"\nJugadas donde el DQN piensa a futuro y el miope no ({len(ejemplos)} casos en total):")
    for e in elegidos[:8]:
        print(f"  turno {e['turno']}, tirada {e['tirada']}, dados {e['dados']} | libres: {e['libres']}\n"
              f"     miope: {e['miope_hace']} ({e['pts_esperados_miope']})  ->  "
              f"DQN: {e['dqn_hace']} ({e['pts_esperados_dqn']})  [{e['veces']} veces]")

    grafico_curva(args.curva, {n: r["media"] for n, r in resumen.items()}, OUT / "partida_curva.png")
    grafico_comparacion(resumen, OUT / "partida_comparacion.png")
    grafico_categorias(planillas, OUT / "partida_categorias.png")
    print(f"\nResultados en {OUT}")


if __name__ == "__main__":
    main()
