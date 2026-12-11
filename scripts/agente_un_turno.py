"""Etapa 2: agente de Q-learning que aprende a jugar UN turno de Generala.

Para cada escenario (conjunto de categorías libres):
  1. calcula la política óptima exacta (programación dinámica),
  2. entrena el agente y registra su curva de aprendizaje,
  3. compara puntaje esperado de: óptimo, agente, jugador por reglas, aleatorio,
  4. busca jugadas donde el agente y el jugador por reglas deciden distinto.

Uso:  python scripts/agente_un_turno.py [--episodios 2000000]
Salida en resultados/: un_turno_resumen.csv, un_turno_curvas.png, un_turno_jugadas.csv,
                       un_turno_politicas.npz (tablas Q del agente, para la app)
"""

import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generala import JugadorReglas  # noqa: E402
from generala.reglas import CATEGORIAS  # noqa: E402
from generala.un_turno import (  # noqa: E402
    DADOS, MAX_TIRADAS, N_ACCIONES, N_DADOS, P, PLANTARSE, PROB_INICIAL,
    AgenteQLearning, Escenario, coincidencia, guardados, politica_de_jugador,
    resolver_optimo, tabla_de_jugador, valor_esperado, visitas,
)

SALIDA = Path(__file__).resolve().parents[1] / "resultados"

# (nombre, categorías libres, multiplicador de episodios)
# "Solo Generala" tiene recompensa escasa (solo ~4,6% de los turnos suman algo),
# así que necesita unas 3 veces más entrenamiento para converger.
ESCENARIOS = [
    ("Inicio de partida", list(range(11)), 1),
    ("Solo numeros", ["1", "2", "3", "4", "5", "6"], 1),
    ("Faltan Escalera, Full, 1 y 2", ["Escalera", "Full", "1", "2"], 1),
    ("Solo Generala", ["Generala"], 3),
]


def valor_aleatorio(esc):
    """Puntaje esperado de elegir cualquier acción al azar (uniforme)."""
    V = np.zeros((MAX_TIRADAS, N_DADOS))
    V[-1] = esc.recompensa[-1]
    for t in reversed(range(MAX_TIRADAS - 1)):
        seguir = (P @ V[t + 1]).sum(axis=0)          # suma sobre las 31 máscaras
        V[t] = (seguir + esc.recompensa[t]) / N_ACCIONES
    return float(PROB_INICIAL @ V[0])


def correr_escenario(args):
    nombre, libres, episodios, semilla = args
    esc = Escenario(nombre, libres)
    Q_opt, V_opt = resolver_optimo(esc)
    pol_opt = Q_opt.argmax(axis=2)
    pesos = visitas(pol_opt, esc)
    optimo = float(PROB_INICIAL @ V_opt[0])

    curva = []

    def registrar(n, ag):
        pol = ag.politica()
        curva.append((n, valor_esperado(esc, pol)[0], coincidencia(pol, Q_opt, pesos)))

    t0 = time.time()
    agente = AgenteQLearning(esc, semilla=semilla, alpha_exp=0.8)
    registrar(0, agente)
    agente.entrenar(episodios, callback=registrar, cada=max(episodios // 40, 1))
    duracion = time.time() - t0

    pol_ag = agente.politica()
    reglas = JugadorReglas()
    pol_reglas = tabla_de_jugador(reglas, esc)

    return {
        "nombre": nombre,
        "libres": libres,
        "optimo": optimo,
        "agente": valor_esperado(esc, pol_ag)[0],
        "reglas": valor_esperado(esc, politica_de_jugador(reglas, esc))[0],
        "aleatorio": valor_aleatorio(esc),
        "coinc_agente": coincidencia(pol_ag, Q_opt, pesos),
        "coinc_reglas": coincidencia(pol_reglas, Q_opt, pesos),
        "curva": curva,
        "segundos": duracion,
        "Q_agente": agente.Q,
        "Q_opt": Q_opt,
        "pol_reglas": pol_reglas,
        "pesos": pesos,
        "episodios": episodios,
    }


def describir(dados, a):
    if a == PLANTARSE:
        return "plantarse"
    g = guardados(dados, a)
    return f"guardar {g}" if g else "tirar los 5"


def jugadas_distintas(res, max_filas=6):
    """Decisiones frecuentes donde el agente se aparta de las reglas y gana puntos."""
    Q_opt, Q_ag, pol_reglas, pesos = res["Q_opt"], res["Q_agente"], res["pol_reglas"], res["pesos"]
    filas = []
    for t in range(MAX_TIRADAS - 1):
        for i in range(N_DADOS):
            a_ag = int(Q_ag[t, i].argmax())
            a_re = int(pol_reglas[t, i])
            ganancia = Q_opt[t, i, a_ag] - Q_opt[t, i, a_re]
            if ganancia > 0.5 and pesos[t, i] > 0:
                filas.append({
                    "escenario": res["nombre"],
                    "tirada": t + 1,
                    "dados": " ".join(map(str, DADOS[i])),
                    "reglas_hace": describir(DADOS[i], a_re),
                    "agente_hace": describir(DADOS[i], a_ag),
                    "pts_esperados_reglas": round(Q_opt[t, i, a_re], 2),
                    "pts_esperados_agente": round(Q_opt[t, i, a_ag], 2),
                    "ganancia": round(ganancia, 2),
                    "frecuencia_%": round(100 * pesos[t, i], 3),
                    "_impacto": ganancia * pesos[t, i],
                })
    filas.sort(key=lambda f: -f["_impacto"])
    return filas[:max_filas]


def graficar_curvas(resultados, ruta):
    fig, ejes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, res in zip(ejes.flat, resultados):
        n, v, _ = zip(*res["curva"])
        n = np.array(n) / 1e6
        pct = 100 * np.array(v) / res["optimo"]
        ax.plot(n, pct, color="#2f6fdb", linewidth=2, label="Agente (Q-learning)")
        ax.axhline(100, color="#1b9e5a", linestyle="--", linewidth=1.2, label="Óptimo exacto")
        ax.axhline(100 * res["reglas"] / res["optimo"], color="#e07b39", linestyle=":",
                   linewidth=1.5, label="Jugador por reglas")
        ax.axhline(100 * res["aleatorio"] / res["optimo"], color="#9aa5b1", linestyle=":",
                   linewidth=1.2, label="Aleatorio")
        ax.set_title(f"{res['nombre']}  (óptimo: {res['optimo']:.2f} pts)", fontsize=10)
        ax.set_ylim(0, 105)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    for ax in ejes[1]:
        ax.set_xlabel("Turnos de entrenamiento (millones)")
    for ax in ejes[:, 0]:
        ax.set_ylabel("% del puntaje óptimo")
    ejes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Aprendizaje del agente en un turno de Generala", fontsize=12)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodios", type=int, default=2_000_000)
    args = parser.parse_args()
    SALIDA.mkdir(exist_ok=True)

    tareas = [(n, l, args.episodios * k, s) for s, (n, l, k) in enumerate(ESCENARIOS)]
    with Pool() as pool:
        resultados = pool.map(correr_escenario, tareas)

    # ------------------------------------------------------------- resumen
    print(f"\n{'escenario':30s}{'óptimo':>8s}{'agente':>8s}{'reglas':>8s}{'azar':>7s}"
          f"{'coinc.ag':>10s}{'coinc.reg':>10s}")
    with open(SALIDA / "un_turno_resumen.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["escenario", "categorias_libres", "optimo", "agente", "reglas", "aleatorio",
                    "agente_%_optimo", "reglas_%_optimo",
                    "coincidencia_agente_%", "coincidencia_reglas_%", "episodios", "segundos"])
        for r in resultados:
            libres = " ".join(CATEGORIAS[c] if isinstance(c, int) else c for c in r["libres"])
            w.writerow([r["nombre"], libres] + [round(r[k], 3) for k in
                        ("optimo", "agente", "reglas", "aleatorio")] +
                       [round(100 * r["agente"] / r["optimo"], 1),
                        round(100 * r["reglas"] / r["optimo"], 1),
                        round(r["coinc_agente"], 1), round(r["coinc_reglas"], 1),
                        r["episodios"], round(r["segundos"], 1)])
            print(f"{r['nombre']:30s}{r['optimo']:8.2f}{r['agente']:8.2f}{r['reglas']:8.2f}"
                  f"{r['aleatorio']:7.2f}{r['coinc_agente']:9.1f}%{r['coinc_reglas']:9.1f}%")

    # ------------------------------------------------- jugadas distintas
    filas = [f for r in resultados for f in jugadas_distintas(r)]
    columnas = [k for k in filas[0] if not k.startswith("_")] if filas else []
    with open(SALIDA / "un_turno_jugadas.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)
    print("\nJugadas donde el agente le gana al jugador por reglas (más frecuentes):")
    for f in filas:
        print(f"  [{f['escenario']}] tirada {f['tirada']}, dados {f['dados']}: "
              f"reglas '{f['reglas_hace']}' ({f['pts_esperados_reglas']}) vs "
              f"agente '{f['agente_hace']}' ({f['pts_esperados_agente']}), "
              f"frecuencia {f['frecuencia_%']}%")

    graficar_curvas(resultados, SALIDA / "un_turno_curvas.png")
    np.savez_compressed(SALIDA / "un_turno_politicas.npz",
                        **{f"Q_{i}": r["Q_agente"] for i, r in enumerate(resultados)},
                        nombres=np.array([r["nombre"] for r in resultados]))
    print(f"\nResultados guardados en {SALIDA}")


if __name__ == "__main__":
    main()
