"""Pruebas de reglas y motor. Ejecutar: python -m unittest discover tests"""

import unittest

from generala import JugadorAleatorio, JugadorReglas, Partida, jugar_partida, puntaje
from generala.juego import OFFSET_ANOTAR, accion_anotar


class TestPuntajes(unittest.TestCase):
    def test_numeros(self):
        self.assertEqual(puntaje([3, 3, 3, 1, 6], "3"), 9)
        self.assertEqual(puntaje([3, 3, 3, 1, 6], "6"), 6)
        self.assertEqual(puntaje([3, 3, 3, 1, 6], "5"), 0)

    def test_escalera(self):
        self.assertEqual(puntaje([1, 2, 3, 4, 5], "Escalera"), 20)
        self.assertEqual(puntaje([6, 5, 4, 3, 2], "Escalera", servida=True), 25)
        self.assertEqual(puntaje([1, 3, 4, 5, 6], "Escalera"), 0)

    def test_full(self):
        self.assertEqual(puntaje([2, 2, 5, 5, 5], "Full"), 30)
        self.assertEqual(puntaje([2, 2, 5, 5, 5], "Full", servida=True), 35)
        self.assertEqual(puntaje([5, 5, 5, 5, 5], "Full"), 0)

    def test_poker(self):
        self.assertEqual(puntaje([4, 4, 4, 4, 1], "Poker"), 40)
        self.assertEqual(puntaje([4, 4, 4, 4, 4], "Poker", servida=True), 45)
        self.assertEqual(puntaje([4, 4, 4, 1, 1], "Poker"), 0)

    def test_generala_y_doble(self):
        self.assertEqual(puntaje([6] * 5, "Generala"), 50)
        self.assertEqual(puntaje([6] * 5, "Doble Generala"), 0)
        self.assertEqual(puntaje([6] * 5, "Doble Generala", generala_anotada_con_50=True), 100)


class TestMotor(unittest.TestCase):
    def test_tiradas_y_acciones(self):
        p = Partida(semilla=1)
        self.assertEqual(p.tirada, 1)
        self.assertIn(0, p.acciones_legales())
        p.paso(0)
        p.paso(0)
        self.assertEqual(p.tirada, 3)
        # en la tercera tirada solo se puede anotar
        self.assertTrue(all(a >= OFFSET_ANOTAR for a in p.acciones_legales()))

    def test_guardar_respeta_dados(self):
        p = Partida(semilla=2)
        antes = list(p.dados)
        p.paso(0b00111)  # guarda los tres primeros
        for d in antes[:3]:
            self.assertIn(d, p.dados)

    def test_no_se_anota_dos_veces(self):
        p = Partida(semilla=3)
        p.paso(accion_anotar("6"))
        self.assertNotIn(accion_anotar("6"), p.acciones_legales())
        with self.assertRaises(ValueError):
            p.paso(accion_anotar("6"))

    def test_partida_completa(self):
        for jugador in (JugadorAleatorio(semilla=0), JugadorReglas()):
            partida = jugar_partida(jugador, semilla=5)
            self.assertTrue(partida.terminada)
            self.assertNotIn(None, partida.planilla)

    def test_reproducible(self):
        a = jugar_partida(JugadorReglas(), semilla=42).total
        b = jugar_partida(JugadorReglas(), semilla=42).total
        self.assertEqual(a, b)



class TestUnTurno(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from generala import un_turno
        cls.ut = un_turno

    def test_transiciones_son_probabilidades(self):
        import numpy as np
        self.assertEqual(len(self.ut.DADOS), 252)
        self.assertTrue(np.allclose(self.ut.P.sum(axis=2), 1))
        self.assertAlmostEqual(self.ut.PROB_INICIAL.sum(), 1)

    def test_probabilidad_de_generala_conocida(self):
        # Valor publicado: con juego óptimo, la Generala sale en ~4,60% de los turnos
        esc = self.ut.Escenario("Solo Generala", ["Generala"])
        _, V = self.ut.resolver_optimo(esc)
        prob = (self.ut.PROB_INICIAL @ V[0]) / 50
        self.assertAlmostEqual(prob, 0.0460, places=4)

    def test_evaluador_coincide_con_optimo(self):
        esc = self.ut.Escenario("Inicio", range(11))
        Q, V = self.ut.resolver_optimo(esc)
        valor, _ = self.ut.valor_esperado(esc, Q.argmax(axis=2))
        self.assertAlmostEqual(valor, float(self.ut.PROB_INICIAL @ V[0]), places=9)


class TestPartidaCompleta(unittest.TestCase):
    def test_gradiente_de_la_red(self):
        import numpy as np
        from generala.red import MLP
        red = MLP([5, 7, 3], semilla=1)
        red.W = [w.astype(np.float64) for w in red.W]
        red.b = [b.astype(np.float64) for b in red.b]
        x = np.random.default_rng(0).standard_normal((4, 5))
        G = np.random.default_rng(1).standard_normal((4, 3))
        red.forward(x, guardar=True)
        analitico = red.backward(G)[0]
        e = 1e-6
        numerico = np.zeros_like(red.W[0])
        for i in range(5):
            for j in range(7):
                red.W[0][i, j] += e
                a = (red.forward(x) * G).sum()
                red.W[0][i, j] -= 2 * e
                b = (red.forward(x) * G).sum()
                red.W[0][i, j] += e
                numerico[i, j] = (a - b) / (2 * e)
        self.assertLess(np.abs(numerico - analitico).max(), 1e-6)

    def test_entorno_vectorizado_reproduce_al_azar(self):
        import numpy as np
        from generala.dqn import EntornoVec, acciones_legales
        env, rng, tot = EntornoVec(1000, semilla=0), np.random.default_rng(0), []
        while len(tot) < 2000:
            s = env.estado()
            legales = acciones_legales(s[1], s[2])
            _, fin, t = env.paso((rng.random(legales.shape) * legales).argmax(1))
            tot += t.tolist()
            env.reiniciar_terminadas(fin)
        self.assertAlmostEqual(np.mean(tot), 20.2, delta=1.5)   # etapa 1: 20,2

    def test_q_turno_coincide_con_tabla_optima(self):
        import numpy as np
        from generala.optimo_partida import TODAS, cargar_o_resolver, q_turno
        from pathlib import Path
        V, POL = cargar_o_resolver(Path(__file__).resolve().parents[1] / "resultados" / "optimo_partida.npz")
        Q = q_turno(V, TODAS, 0)
        self.assertAlmostEqual(V[TODAS, 0], 159.618, places=2)
        filas = np.arange(Q.shape[1])
        for t in range(3):
            np.testing.assert_allclose(Q[t, filas, POL[TODAS, 0, t]], Q[t].max(axis=1), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
