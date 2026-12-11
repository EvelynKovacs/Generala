// Juega partidas completas en Node usando la misma función recomendar() de la app.
// Verifica que el mapeo de posiciones (dados sin ordenar) da el mismo nivel que en Python (~156).
const M = require("../app/modelo_generala.js");
const pesos = JSON.parse(require("fs").readFileSync(require("path").join(__dirname, "..", "app", "pesos.json")));
const f = M.crearRed(pesos);
const N = +(process.argv[2] || 2000);
const r = () => 1 + Math.floor(Math.random() * 6);
let suma = 0;
for (let k = 0; k < N; k++) {
  const pl = Array(11).fill(null);
  for (let turno = 0; turno < 11; turno++) {
    let dados = [r(), r(), r(), r(), r()], t = 0;
    for (;;) {
      const g = pl[M.GEN] === 50;
      const o = M.recomendar(f, dados, t, pl.map((p) => p === null), g)[0];
      if (o.tipo === "anotar") { pl[o.categoria] = M.puntaje(dados, o.categoria, t === 0, g); break; }
      dados = dados.map((v, i) => (o.posiciones.includes(i) ? v : r())); t++;
    }
  }
  suma += pl.reduce((a, b) => a + b, 0);
}
console.log(`Promedio en ${N} partidas jugadas con la lógica de la app: ${(suma / N).toFixed(1)}`);
