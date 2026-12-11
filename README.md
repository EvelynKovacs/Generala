# Generala

Proyecto final de la materia Inteligencia Artificial (UNPSJB).
Un agente de aprendizaje por refuerzo aprende a jugar a la Generala y una app
web recomienda la jugada: los dados se cargan tocándolos o se tiran
virtualmente, y la red entrenada corre en el navegador, sin servidor.

**App:** https://evelynkovacs.github.io/Generala/ (el mismo archivo está en
`docs/index.html` y se puede abrir con doble clic en cualquier navegador, sin
instalar nada).

## Estructura

```
generala/
  reglas.py      categorías y puntajes (variante documentada en el archivo)
  juego.py       motor de la partida; sirve también como entorno de RL
  jugadores.py   jugadores de referencia: Aleatorio y Reglas
  un_turno.py    problema de un turno: óptimo exacto (programación dinámica)
                 y agente de Q-learning tabular
  optimo_partida.py  óptimo exacto de la partida completa (techo teórico)
  red.py         red neuronal en NumPy: forward, backpropagation, Adam
  dqn.py         Double DQN, entorno vectorizado, memoria de repetición
scripts/
  simular_baselines.py      Día 1: estadísticas de los jugadores de referencia
  dia2_agente_un_turno.py   Día 2: entrena y evalúa el agente de un turno
  dia3_entrenar_dqn.py      Día 3: entrena el DQN (~22 min, 500.000 partidas)
  dia3_evaluar.py           Día 3: compara los 5 jugadores en 10.000 partidas
tests/
  test_generala.py       pruebas de reglas y motor
app/
  plantilla.html         interfaz de la app (HTML + CSS + JS)
  modelo_generala.js     reglas, entrada de la red y red DQN en JavaScript
  generala.html          app armada: un solo archivo, se abre en el celular
docs/
  index.html             copia de la app para GitHub Pages
resultados/              CSV y gráficos generados
```

## Uso

```bash
pip install -r requirements.txt
python -m unittest discover tests
python scripts/simular_baselines.py --partidas 10000
python scripts/dia2_agente_un_turno.py        # ~3 min con 2 núcleos
python scripts/dia3_entrenar_dqn.py --iteraciones 60000 --frac-exploracion 0.3 --evaluar-cada 2000
python scripts/dia3_evaluar.py
python scripts/construir_app.py               # arma app/generala.html con la red entrenada
node tests/test_app.js                        # paridad Python vs JavaScript
node tests/simular_app.js 3000                # partidas completas con la lógica de la app
```

## Acciones del motor

- `0..30`: volver a tirar. La acción es una máscara de 5 bits con los dados
  que se guardan (dados ordenados de menor a mayor). 31 no se permite.
- `32..42`: anotar en la categoría `acción - 32`.

## Avance

- [x] Día 1: simulador, reglas, jugadores de referencia, estadísticas
- [x] Día 2: agente de un turno (Q-learning vs óptimo exacto)
- [x] Día 3: agente de partida completa (DQN en NumPy) vs óptimo exacto
- [x] Día 4-5: app web para celular, sin cámara: los dados se cargan tocándolos
      o se tiran virtuales; la red corre en el navegador, sin servidor
- [ ] Días 6-7: informe y presentación

## Resultados del Día 2 (puntaje esperado en un turno)

| Escenario | Óptimo | Agente | Reglas | Azar |
|---|---|---|---|---|
| Inicio de partida | 23,23 | 23,19 | 19,87 | 10,44 |
| Solo números | 14,72 | 14,70 | 12,67 | 8,75 |
| Faltan Escalera, Full, 1 y 2 | 13,47 | 13,38 | 11,94 | 3,71 |
| Solo Generala | 2,30 | 2,29 | 2,30 | 0,04 |

Valores exactos (no simulados), calculados sobre la distribución real de
tiradas. Verificados contra 200.000 turnos simulados con el motor del Día 1.

## Resultados del Día 3 (partida completa, mismas 10.000 partidas)

| Jugador | Puntaje promedio | % del óptimo |
|---|---|---|
| Aleatorio | 20,2 ± 0,2 | 12,7% |
| Reglas | 139,3 ± 0,7 | 87,3% |
| Miope (Día 2) | 150,5 ± 0,8 | 94,3% |
| **DQN** | **156,4 ± 0,7** | **98,0%** |
| Óptimo exacto | 159,6 (calculado) | 100% |

Red: 63 entradas -> 256 -> 256 -> 43 acciones (ReLU), Double DQN, red
objetivo con actualización suave (tau = 0,005), Huber, Adam, 256 partidas en
paralelo, exploración epsilon 1 -> 0,02 en el primer 30% del entrenamiento.

## App (Días 4-5)

Se descartó la cámara: los dados se cargan con un teclado de 6 caras o se tiran
virtuales. La red entrenada en Python se exporta en base64 dentro del HTML y
corre en el navegador (unas 93.000 operaciones por consulta, instantáneo en
un celular). Verificaciones:

- 3.000 estados al azar: la app elige la misma acción que Python en el 100%,
  con diferencia máxima en Q de 1,4e-6 (precisión de float32).
- 3.000 partidas completas jugadas con la lógica de la app: 157,4 puntos
  promedio, dentro del margen de los 156,4 medidos en Python.

Para publicarla alcanza cualquier hosting estático (GitHub Pages, un Space
estático de Hugging Face) subiendo `app/generala.html`.
