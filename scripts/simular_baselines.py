"""Simula partidas de los jugadores de referencia y guarda estadísticas.

Uso:  python scripts/simular_baselines.py --partidas 10000
Salida: resultados/baselines_resumen.csv, resultados/baselines_categorias.csv,
        resultados/baselines_distribucion.png
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generala import CATEGORIAS, JugadorAleatorio, JugadorReglas, jugar_partida  # noqa: E402

SALIDA = Path(__file__).resolve().parents[1] / "resultados"


def simular(jugador, n, semilla_base):
    totales = np.zeros(n)
    planillas = np.zeros((n, len(CATEGORIAS)))
    for i in range(n):
        partida = jugar_partida(jugador, semilla=semilla_base + i)
        totales[i] = partida.total
        planillas[i] = partida.planilla
    return totales, planillas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partidas", type=int, default=10_000)
    args = parser.parse_args()
    SALIDA.mkdir(exist_ok=True)

    jugadores = [JugadorAleatorio(semilla=0), JugadorReglas()]
    resultados = {}
    for jugador in jugadores:
        t0 = time.time()
        # misma semilla para ambos: los dos juegan con la misma secuencia de partidas
        resultados[jugador.nombre] = simular(jugador, args.partidas, semilla_base=1_000_000)
        print(f"{jugador.nombre}: {args.partidas} partidas en {time.time() - t0:.1f} s")

    # ---------------------------------------------------------------- resumen
    with open(SALIDA / "baselines_resumen.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["jugador", "partidas", "promedio", "desvio", "p10", "mediana", "p90", "maximo"])
        for nombre, (tot, _) in resultados.items():
            fila = [nombre, len(tot), tot.mean(), tot.std(), *np.percentile(tot, [10, 50, 90]), tot.max()]
            w.writerow([fila[0], fila[1]] + [round(x, 1) for x in fila[2:]])
            ic = 1.96 * tot.std() / np.sqrt(len(tot))
            print(f"  {nombre:9s} promedio {tot.mean():6.1f} ± {ic:.1f} (IC 95%)  "
                  f"desvío {tot.std():5.1f}  mediana {np.median(tot):.0f}  máx {tot.max():.0f}")

    # ---------------------------------------------------------- por categoría
    with open(SALIDA / "baselines_categorias.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["categoria"] + [f"{n}_promedio" for n in resultados] + [f"{n}_%lograda" for n in resultados])
        print(f"\n  {'categoría':15s}" + "".join(f"{n:>22s}" for n in resultados))
        for j, cat in enumerate(CATEGORIAS):
            prom = [pl[:, j].mean() for _, pl in resultados.values()]
            logr = [100 * (pl[:, j] > 0).mean() for _, pl in resultados.values()]
            w.writerow([cat] + [round(x, 2) for x in prom] + [round(x, 1) for x in logr])
            print(f"  {cat:15s}" + "".join(f"{p:9.1f} pts ({l:5.1f}%)" for p, l in zip(prom, logr)))

    # ---------------------------------------------------------------- gráfico
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colores = {"Aleatorio": "#9aa5b1", "Reglas": "#2f6fdb"}
    bins = np.arange(0, 401, 10)
    for nombre, (tot, _) in resultados.items():
        ax.hist(tot, bins=bins, alpha=0.75, label=f"{nombre} (prom. {tot.mean():.0f})",
                color=colores.get(nombre))
        ax.axvline(tot.mean(), color=colores.get(nombre), linestyle="--", linewidth=1)
    ax.set_xlabel("Puntaje final de la partida")
    ax.set_ylabel("Cantidad de partidas")
    ax.set_title(f"Generala: puntaje de los jugadores de referencia ({args.partidas:,} partidas c/u)".replace(",", "."))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(SALIDA / "baselines_distribucion.png", dpi=150)
    print(f"\nResultados guardados en {SALIDA}")


if __name__ == "__main__":
    main()
