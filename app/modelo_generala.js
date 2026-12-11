/* Modelo de la Generala para el navegador: reglas, entrada de la red y la red
   DQN entrenada en Python (etapa 3). Es una traducción 1 a 1 de
   generala/reglas.py y generala/dqn.py; tests/test_app.js verifica que da las
   mismas decisiones que Python.

   Funciona en el navegador (window.ModeloGenerala) y en Node (require). */
(function (raiz, fabrica) {
  if (typeof module === "object" && module.exports) module.exports = fabrica();
  else raiz.ModeloGenerala = fabrica();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const CATEGORIAS = ["1", "2", "3", "4", "5", "6", "Escalera", "Full", "Póker", "Generala", "Doble Generala"];
  const GEN = 9;
  const N_ACCIONES = 43;
  const OFFSET_ANOTAR = 32;
  const ESCALA = 50;

  function conteos(dados) {
    const c = [0, 0, 0, 0, 0, 0];
    for (const d of dados) c[d - 1]++;
    return c;
  }

  // Puntos de anotar `dados` en la categoría c (0..10). 0 = tachar.
  function puntaje(dados, c, servida, generalaCon50) {
    const n = conteos(dados);
    if (c <= 5) return (c + 1) * n[c];
    const bonus = servida ? 5 : 0;
    const max = Math.max(...n);
    const distintos = n.filter((x) => x > 0).length;
    if (c === 6) {
      const esc = distintos === 5 && (n[0] === 0 || n[5] === 0);
      return esc ? 20 + bonus : 0;
    }
    if (c === 7) {
      const f = n.filter((x) => x > 0).sort();
      return f.length === 2 && f[0] === 2 && f[1] === 3 ? 30 + bonus : 0;
    }
    if (c === 8) return max >= 4 ? 40 + bonus : 0;
    if (c === 9) return max === 5 ? 50 : 0;
    if (c === 10) return max === 5 && generalaCon50 ? 100 : 0;
    throw new Error("categoría desconocida " + c);
  }

  // Vector de 63 entradas, igual que generala/dqn.py::caracteristicas.
  // dados: 5 valores ORDENADOS; tirada: 0..2; libres: 11 booleanos; g: booleano
  function caracteristicas(dados, tirada, libres, g) {
    const f = new Float32Array(63);
    const n = conteos(dados);
    for (let v = 0; v < 6; v++) f[6 * v + n[v]] = 1;
    f[36 + tirada] = 1;
    let nLibres = 0;
    for (let c = 0; c < 11; c++) {
      if (libres[c]) {
        f[39 + c] = 1;
        f[51 + c] = puntaje(dados, c, tirada === 0, g) / ESCALA;
        nLibres++;
      }
    }
    f[50] = g ? 1 : 0;
    f[62] = nLibres / 11;
    return f;
  }

  function accionesLegales(tirada, libres) {
    const m = new Array(N_ACCIONES).fill(false);
    if (tirada < 2) for (let a = 0; a < 31; a++) m[a] = true;
    for (let c = 0; c < 11; c++) if (libres[c]) m[OFFSET_ANOTAR + c] = true;
    return m;
  }

  // ------------------------------------------------------------------ red
  function decodificar(b64) {
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  function crearRed(pesos) {
    const capas = pesos.capas.map((c) => ({ W: decodificar(c.W), b: decodificar(c.b), nIn: c.nIn, nOut: c.nOut }));
    return function forward(x) {
      let h = x;
      capas.forEach((capa, k) => {
        const out = new Float32Array(capa.nOut);
        out.set(capa.b);
        for (let i = 0; i < capa.nIn; i++) {
          const xi = h[i];
          if (xi === 0) continue;
          const fila = i * capa.nOut;
          for (let j = 0; j < capa.nOut; j++) out[j] += xi * capa.W[fila + j];
        }
        if (k < capas.length - 1) for (let j = 0; j < out.length; j++) if (out[j] < 0) out[j] = 0;
        h = out;
      });
      return h;
    };
  }

  /* Recomendación para un estado de la app.
     dados: 5 valores en cualquier orden. Devuelve las acciones legales
     ordenadas de mejor a peor, cada una con:
       tipo "guardar" (posiciones originales a guardar) o "anotar" (categoría),
       puntos esperados de acá al final de la partida (Q x 50). */
  function recomendar(forward, dados, tirada, libres, g) {
    const orden = dados.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const ordenados = orden.map((p) => p[0]);
    const q = forward(caracteristicas(ordenados, tirada, libres, g));
    const legales = accionesLegales(tirada, libres);
    const opciones = [];
    for (let a = 0; a < N_ACCIONES; a++) {
      if (!legales[a]) continue;
      const esperado = q[a] * ESCALA;
      if (a >= OFFSET_ANOTAR) {
        const c = a - OFFSET_ANOTAR;
        opciones.push({ accion: a, tipo: "anotar", categoria: c, puntos: puntaje(ordenados, c, tirada === 0, g), esperado });
      } else {
        const posiciones = [];
        for (let b = 0; b < 5; b++) if ((a >> b) & 1) posiciones.push(orden[b][1]);
        opciones.push({ accion: a, tipo: "guardar", posiciones, valores: posiciones.map((p) => dados[p]).sort(), esperado });
      }
    }
    opciones.sort((x, y) => y.esperado - x.esperado);
    // máscaras distintas que guardan los mismos valores son la misma jugada
    const vistas = new Set();
    return opciones.filter((o) => {
      const clave = o.tipo === "guardar" ? "g" + o.valores.join("") : "a" + o.categoria;
      if (vistas.has(clave)) return false;
      vistas.add(clave);
      return true;
    });
  }

  return { CATEGORIAS, GEN, OFFSET_ANOTAR, ESCALA, puntaje, caracteristicas, accionesLegales, crearRed, recomendar };
});
