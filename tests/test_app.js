// Prueba de paridad: la red en JavaScript decide igual que en Python.
// Ejecutar después de `python scripts/construir_app.py`:  node tests/test_app.js
const fs = require("fs");
const path = require("path");
const M = require("../app/modelo_generala.js");

const raiz = path.join(__dirname, "..");
const pesos = JSON.parse(fs.readFileSync(path.join(raiz, "app", "pesos.json")));
const casos = JSON.parse(fs.readFileSync(path.join(__dirname, "casos_app.json")));
const forward = M.crearRed(pesos);

let iguales = 0;
let maxDif = 0;
for (const c of casos) {
  const q = forward(M.caracteristicas(c.dados, c.tirada, c.libres, c.g));
  const legal = M.accionesLegales(c.tirada, c.libres);
  let mejor = -1;
  for (let a = 0; a < 43; a++) {
    if (!legal[a]) continue;
    if (mejor < 0 || q[a] > q[mejor]) mejor = a;
    maxDif = Math.max(maxDif, Math.abs(q[a] - c.q[a]));
  }
  if (mejor === c.accion) iguales++;
}

// Reglas de puntaje: casos conocidos
const P = M.puntaje;
const chequeos = [
  [P([3, 3, 3, 1, 6], 2, false, false), 9],
  [P([1, 2, 3, 4, 5], 6, false, false), 20],
  [P([6, 5, 4, 3, 2], 6, true, false), 25],
  [P([1, 3, 4, 5, 6], 6, false, false), 0],
  [P([2, 2, 5, 5, 5], 7, true, false), 35],
  [P([5, 5, 5, 5, 5], 7, false, false), 0],
  [P([4, 4, 4, 4, 4], 8, true, false), 45],
  [P([6, 6, 6, 6, 6], 9, true, false), 50],
  [P([6, 6, 6, 6, 6], 10, false, true), 100],
  [P([6, 6, 6, 6, 6], 10, false, false), 0],
];
const reglasOk = chequeos.every(([obt, esp]) => obt === esp);

console.log(`Decisiones iguales a Python: ${iguales}/${casos.length}`);
console.log(`Diferencia máxima en Q: ${maxDif.toExponential(2)}`);
console.log(`Reglas de puntaje: ${reglasOk ? "OK" : "FALLAN"}`);
if (iguales !== casos.length || maxDif > 1e-4 || !reglasOk) process.exit(1);
