"""Etapa 3: entrena el agente DQN para la partida completa de Generala.

Uso:  python scripts/entrenar_dqn.py [--iteraciones 40000] [--semilla 0]
Salida: resultados/dqn_pesos.npz, resultados/partida_curva.csv

Cada iteración: las 256 partidas en paralelo dan un paso (256 transiciones a
la memoria) y la red hace `--actualizaciones` pasos de gradiente.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generala.dqn import AgenteDQN, EntornoVec, Memoria, evaluar  # noqa: E402

SALIDA = Path(__file__).resolve().parents[1] / "resultados"
OPTIMO = 159.62  # valor exacto (generala/optimo_partida.py)


def lineal(inicio, fin, frac):
    return inicio + (fin - inicio) * min(max(frac, 0.0), 1.0)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--iteraciones", type=int, default=40_000)
    pa.add_argument("--partidas-paralelas", type=int, default=256)
    pa.add_argument("--actualizaciones", type=int, default=2)
    pa.add_argument("--lote", type=int, default=512)
    pa.add_argument("--ocultas", type=int, nargs="+", default=[256, 256])
    pa.add_argument("--lr", type=float, nargs=2, default=[5e-4, 3e-5], help="inicial final")
    pa.add_argument("--epsilon", type=float, nargs=2, default=[1.0, 0.02], help="inicial final")
    pa.add_argument("--frac-exploracion", type=float, default=0.5)
    pa.add_argument("--tau", type=float, default=0.005)
    pa.add_argument("--memoria", type=int, default=1_000_000)
    pa.add_argument("--evaluar-cada", type=int, default=1000)
    pa.add_argument("--semilla", type=int, default=0)
    pa.add_argument("--salida", default=str(SALIDA / "dqn_pesos.npz"))
    args = pa.parse_args()
    SALIDA.mkdir(exist_ok=True)

    agente = AgenteDQN(tuple(args.ocultas), semilla=args.semilla)
    memoria = Memoria(args.memoria)
    env = EntornoVec(args.partidas_paralelas, semilla=args.semilla + 100)
    curva = []
    partidas_jugadas = 0
    puntajes_recientes = []
    perdida = float("nan")
    mejor = -1
    t0 = time.time()

    for it in range(1, args.iteraciones + 1):
        frac = it / args.iteraciones
        eps = lineal(*args.epsilon, frac / args.frac_exploracion)
        lr = lineal(*args.lr, frac)

        s = env.estado()
        a = agente.actuar(s, eps)
        r, fin, totales = env.paso(a)
        memoria.agregar(s, a, r, env.estado(), fin)
        env.reiniciar_terminadas(fin)
        partidas_jugadas += len(totales)
        puntajes_recientes.extend(totales.tolist())

        if memoria.n >= 20 * args.lote:
            for _ in range(args.actualizaciones):
                perdida = agente.aprender(memoria, args.lote, lr, args.tau)

        if it % args.evaluar_cada == 0 or it == args.iteraciones:
            # evaluación sin exploración sobre 2.000 partidas fijas
            ev = evaluar(agente.online, 2000, semilla=12345).mean()
            entren = np.mean(puntajes_recientes) if puntajes_recientes else float("nan")
            puntajes_recientes = []
            curva.append((it, partidas_jugadas, round(eps, 3), lr, perdida, entren, ev))
            print(f"it {it:6d} | partidas {partidas_jugadas:7d} | eps {eps:.2f} | "
                  f"pérdida {perdida:.4f} | entrenando {entren:6.1f} | "
                  f"evaluación {ev:6.1f} ({100 * ev / OPTIMO:4.1f}% del óptimo) | "
                  f"{(time.time() - t0) / 60:5.1f} min", flush=True)
            # nos quedamos con la mejor red de la fase final (exploración ya baja)
            if frac >= args.frac_exploracion and ev > mejor:
                mejor = ev
                agente.online.guardar(args.salida, evaluacion=ev, iteracion=it)

    if mejor < 0:
        agente.online.guardar(args.salida, evaluacion=curva[-1][-1], iteracion=args.iteraciones)

    ruta_curva = Path(args.salida).with_name(Path(args.salida).stem.replace("pesos", "curva") + ".csv")
    if "dqn_pesos" in Path(args.salida).name:
        ruta_curva = SALIDA / "partida_curva.csv"
    with open(ruta_curva, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteracion", "partidas", "epsilon", "lr", "perdida", "puntaje_entrenando", "puntaje_evaluacion"])
        w.writerows(curva)
    print(f"\nRed guardada en {args.salida} (mejor evaluación {mejor:.1f}); curva en {ruta_curva}")


if __name__ == "__main__":
    main()
