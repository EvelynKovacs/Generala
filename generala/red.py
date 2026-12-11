"""Red neuronal multicapa (MLP) escrita en NumPy, con backpropagation y Adam.

Se implementa a mano para no depender de PyTorch: así el agente corre en
cualquier máquina y en la app del celular, y cada paso del entrenamiento
queda a la vista.

Arquitectura: entrada -> [Lineal -> ReLU] x capas ocultas -> Lineal (Q por acción)
"""

import numpy as np


class MLP:
    def __init__(self, tamanios, semilla=0):
        rng = np.random.default_rng(semilla)
        self.W, self.b = [], []
        for n_in, n_out in zip(tamanios[:-1], tamanios[1:]):
            # inicialización de He, adecuada para ReLU
            self.W.append((rng.standard_normal((n_in, n_out)) * np.sqrt(2 / n_in)).astype(np.float32))
            self.b.append(np.zeros(n_out, dtype=np.float32))
        # la capa de salida arranca chica para que las Q iniciales sean ~0
        self.W[-1] *= 0.1
        self._adam_init()

    # ----------------------------------------------------------- parámetros
    def parametros(self):
        return self.W + self.b

    def copiar_de(self, otra):
        for p, q in zip(self.parametros(), otra.parametros()):
            p[...] = q

    def mezclar_de(self, otra, tau):
        """Actualización suave de la red objetivo: p <- (1-tau) p + tau q."""
        for p, q in zip(self.parametros(), otra.parametros()):
            p *= 1 - tau
            p += tau * q

    def guardar(self, ruta, **extra):
        datos = {f"W{k}": w for k, w in enumerate(self.W)}
        datos.update({f"b{k}": b for k, b in enumerate(self.b)})
        np.savez_compressed(ruta, n_capas=len(self.W), **datos, **extra)

    @classmethod
    def cargar(cls, ruta):
        d = np.load(ruta)
        n = int(d["n_capas"])
        red = cls.__new__(cls)
        red.W = [d[f"W{k}"] for k in range(n)]
        red.b = [d[f"b{k}"] for k in range(n)]
        red._adam_init()
        return red

    # ------------------------------------------------------------- cálculo
    def forward(self, x, guardar=False):
        activ = [x]
        h = x
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if k < len(self.W) - 1:
                h = np.maximum(h, 0)
            activ.append(h)
        if guardar:
            self._activ = activ
        return h

    def backward(self, grad_salida):
        """Gradientes de la pérdida respecto de W y b, dado dPérdida/dSalida."""
        activ = self._activ
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        g = grad_salida
        for k in reversed(range(len(self.W))):
            gW[k] = activ[k].T @ g
            gb[k] = g.sum(axis=0)
            if k > 0:
                g = (g @ self.W[k].T) * (activ[k] > 0)
        return gW + gb

    # ---------------------------------------------------------------- Adam
    def _adam_init(self):
        self.m = [np.zeros_like(p) for p in self.parametros()]
        self.v = [np.zeros_like(p) for p in self.parametros()]
        self.t = 0

    def paso_adam(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8, max_norma=10.0):
        # recorte de la norma global del gradiente, por estabilidad
        norma = np.sqrt(sum(float((g * g).sum()) for g in grads))
        if norma > max_norma:
            grads = [g * (max_norma / norma) for g in grads]
        self.t += 1
        c1 = 1 - beta1 ** self.t
        c2 = 1 - beta2 ** self.t
        for p, g, m, v in zip(self.parametros(), grads, self.m, self.v):
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * g * g
            p -= (lr * (m / c1) / (np.sqrt(v / c2) + eps)).astype(p.dtype)
        return norma
