"""Arma la app web de la Generala (un solo archivo HTML, sin servidor).

Toma la red entrenada (resultados/dqn_pesos.npz), la codifica en base64 y la
inserta junto con app/modelo_generala.js dentro de app/plantilla.html.
Resultado: app/generala.html, que se abre en el celular o se publica en
cualquier hosting estático (GitHub Pages, Hugging Face Spaces estático).

También genera app/pesos.json y tests/casos_app.json para la prueba de
paridad Python <-> JavaScript (node tests/test_app.js).

Uso:  python scripts/construir_app.py
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from generala.dqn import acciones_legales, caracteristicas  # noqa: E402
from generala.red import MLP  # noqa: E402
from generala.un_turno import DADOS  # noqa: E402

APP = RAIZ / "app"


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode()


def exportar_pesos(red):
    return {"capas": [{"W": b64(W), "b": b64(b), "nIn": W.shape[0], "nOut": W.shape[1]}
                      for W, b in zip(red.W, red.b)]}


def casos_de_prueba(red, n=3000, semilla=7):
    rng = np.random.default_rng(semilla)
    casos = []
    for _ in range(n):
        d = int(rng.integers(len(DADOS)))
        t = int(rng.integers(3))
        libres = rng.random(11) < rng.uniform(0.1, 1)
        if not libres.any():
            libres[rng.integers(11)] = True
        g = bool(not libres[9] and rng.random() < 0.3)
        s = (np.array([d]), np.array([t]), libres[None], np.array([g]))
        q = red.forward(caracteristicas(*s))[0].astype(np.float64)
        legal = acciones_legales(s[1], s[2])[0]
        q[~legal] = -np.inf
        casos.append({"dados": list(DADOS[d]), "tirada": t, "libres": libres.tolist(), "g": g,
                      "accion": int(q.argmax()),
                      "q": [None if not np.isfinite(v) else round(float(v), 6) for v in q]})
    return casos


def main():
    red = MLP.cargar(RAIZ / "resultados" / "dqn_pesos.npz")
    pesos = exportar_pesos(red)
    (APP / "pesos.json").write_text(json.dumps(pesos))
    (RAIZ / "tests" / "casos_app.json").write_text(json.dumps(casos_de_prueba(red)))

    plantilla = (APP / "plantilla.html").read_text()
    modelo = (APP / "modelo_generala.js").read_text()
    html = (plantilla.replace("/*__MODELO__*/", modelo)
                     .replace("/*__PESOS__*/null", json.dumps(pesos)))
    # documento completo: funciona igual abierto con doble clic o servido por GitHub Pages
    html = ('<!DOCTYPE html>\n<html lang="es">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            '</head>\n<body>\n' + html + '\n</body>\n</html>\n')
    (APP / "generala.html").write_text(html)
    (RAIZ / "docs").mkdir(exist_ok=True)
    (RAIZ / "docs" / "index.html").write_text(html)        # página publicada (GitHub Pages)
    print(f"app/generala.html: {len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
