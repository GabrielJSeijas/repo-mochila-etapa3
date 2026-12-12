"""
Neural Shell Projection (NSP) adaptada al problema de la mochila 0/1.

La metaheuristica NSP fue propuesta por otro equipo del curso (Samuel Pina y
Ricardo Garcia) para la k-coloracion de grafos. Aqui se conserva su estructura
y se traducen sus piezas al problema de la mochila:

  coloracion con k colores        ->  vector de bits x (subconjunto de objetos)
  proyeccion a k-1 colores        ->  proyeccion a la meta T = mejor valor + 1
  conflictos (costo)              ->  costo(x) = max(0, T - v(x)) + lam*rho*max(0, w(x) - c)
  costo 0                         ->  x factible con v(x) >= T  (mejora encontrada)
  recolorear un vertice           ->  voltear un objeto (meter / sacar)
  vertices en conflicto           ->  objetos de la ventana que explican el costo
  Shells (agentes efimeros)       ->  igual: turnos de shell_budget movimientos
  politica lineal compartida      ->  igual: 5 rasgos, LMS normalizado
  matriz M (vertice, color)       ->  memoria M[(objeto, estado)]
  tabu sobre (vertice, color)     ->  tabu sobre (objeto, estado anterior)
  firmas Zobrist de fallos        ->  hash Zobrist de 128 bits del conjunto elegido
  Parasito (bola BFS)             ->  bola de rangos consecutivos en el orden por razon p/w

Como n llega a 10^5, los movimientos solo ocurren en un NUCLEO de la mochila (los
objetos cuya razon p/w esta cerca de la del objeto critico del voraz); el resto
queda fijo como en el voraz. Ese es el unico cambio estructural respecto a la idea
original y se justifica con el concepto de "core" de Pisinger.
"""
import math
import random
import time


class NSPMochila:
    def __init__(self, inst, semilla=0, shell_count=5, shell_budget=15,
                 max_estancamiento=25, radio_parasito=3, reward=1.0, penalty=0.25,
                 learning_rate=0.1, exploration_rate=0.33, death_penalty=0.2,
                 tabu_tenure=13, lam=1.0, nucleo=None, ventana=10, muestra=21,
                 restaurar=True):
        self.rng = random.Random(semilla)
        self.shell_count = shell_count
        self.shell_budget = shell_budget
        self.max_estancamiento = max_estancamiento
        self.radio_parasito = radio_parasito
        self.reward = reward
        self.penalty = penalty
        self.lr = learning_rate
        self.eps = exploration_rate
        self.death_penalty = death_penalty
        self.tabu_tenure = tabu_tenure
        self.lam = lam
        self.ventana = ventana
        self.muestra = muestra
        self.restaurar = restaurar

        p = [int(a) for a in inst.p]
        w = [int(a) for a in inst.w]
        n = len(p)
        self.n = n
        self.c = int(inst.c)
        self.orden = sorted(range(n), key=lambda i: (-(p[i] / w[i] if w[i] > 0 else float("inf")), i))
        self.p = [p[i] for i in self.orden]
        self.w = [w[i] for i in self.orden]

        # solucion inicial: voraz por razon
        x = [0] * n
        peso = 0
        valor = 0
        k = None
        for r in range(n):
            if peso + self.w[r] <= self.c:
                x[r] = 1
                peso += self.w[r]
                valor += self.p[r]
            elif k is None:
                k = r
        self.x = x
        self.v = valor
        self.pw = peso
        self.k = n // 2 if k is None else k
        # nucleo alrededor del objeto critico
        mitad = nucleo if nucleo else max(100, int(6 * math.sqrt(n)))
        self.lo = max(0, self.k - mitad)
        self.hi = min(n, self.k + mitad)
        rho = self.p[self.k] / self.w[self.k] if self.w[self.k] > 0 else 1.0
        self.lamrho = lam * max(rho, 1e-9)

        self.T = self.v + 1
        self.mejor_v = self.v
        self.mejor_nucleo = self.x[self.lo:self.hi]
        self.best_cost = self._costo(self.v, self.pw)

        self.z = [self.rng.getrandbits(128) for _ in range(self.hi - self.lo)]
        self.h = 0
        for r in range(self.lo, self.hi):
            if self.x[r]:
                self.h ^= self.z[r - self.lo]
        self.fallos = set()
        self.M1 = {}
        self.M0 = {}
        self.tabu = {}
        self.paso = 0
        self.pesos = [0.0, 1.0, 0.25, 0.1, 0.0]
        self.muertes = 0
        self.parasitos = 0
        self.mejoras = 0
        self.movs = 0

    # ---------------------------------------------------------------- costo
    def _costo(self, v, pw):
        s = self.T - v
        o = pw - self.c
        return (s if s > 0 else 0) + (self.lamrho * o if o > 0 else 0)

    def _meta(self):
        return self.v >= self.T and self.pw <= self.c

    # ----------------------------------------------------------- memoria M
    def _mem(self, r, estado):
        return (self.M1 if estado else self.M0).get(r, 0.0)

    def _mem_add(self, r, estado, d):
        M = self.M1 if estado else self.M0
        M[r] = M.get(r, 0.0) + d

    # --------------------------------------------------------- movimientos
    def _flip(self, r):
        if self.x[r]:
            self.x[r] = 0
            self.v -= self.p[r]
            self.pw -= self.w[r]
        else:
            self.x[r] = 1
            self.v += self.p[r]
            self.pw += self.w[r]
        self.h ^= self.z[r - self.lo]
        self.movs += 1

    def _rasgos(self, r, costo_viejo, costo_nuevo, escala):
        mem = math.tanh(self._mem(r, 1 - self.x[r]) / 5.0)
        mejora = (costo_viejo - costo_nuevo) / escala
        despues = costo_nuevo / escala
        if despues > 5.0:
            despues = 5.0
        return (1.0, mejora, -despues, mem, 1.0 if self.x[r] == 0 else -1.0)

    def _predecir(self, f):
        w = self.pesos
        return w[0] * f[0] + w[1] * f[1] + w[2] * f[2] + w[3] * f[3] + w[4] * f[4]

    def _aprender(self, f, recompensa):
        pred = self._predecir(f)
        err = recompensa - pred
        norma = 1.0 + sum(a * a for a in f)
        paso = self.lr * err / norma
        self.pesos = [max(-5.0, min(5.0, wi + paso * fi)) for wi, fi in zip(self.pesos, f)]

    def _elegir(self, pos, costo_actual):
        a = max(self.lo, pos - self.ventana)
        b = min(self.hi, pos + self.ventana + 1)
        if b - a <= self.muestra:
            cand = range(a, b)
        else:
            cand = self.rng.sample(range(a, b), self.muestra)
        buenos = []
        diferidos = []
        for r in cand:
            if self.x[r]:
                nv, npw = self.v - self.p[r], self.pw - self.w[r]
            else:
                nv, npw = self.v + self.p[r], self.pw + self.w[r]
            hnuevo = self.h ^ self.z[r - self.lo]
            if hnuevo in self.fallos:
                continue
            nc = self._costo(nv, npw)
            escala = self.p[r] + self.lamrho * self.w[r]
            if escala < 1.0:
                escala = 1.0
            f = self._rasgos(r, costo_actual, nc, escala)
            sc = self._predecir(f)
            expira = self.tabu.get((r, self.x[r]), -1)
            if expira >= self.paso and nc >= self.best_cost and not (nv >= self.T and npw <= self.c):
                diferidos.append((sc, r, nc, f, expira))
            else:
                buenos.append((sc, r, nc, f))
        if not buenos and diferidos:
            e = min(d[4] for d in diferidos)
            buenos = [d[:4] for d in diferidos if d[4] == e]
        if not buenos:
            return None
        if len(buenos) > 1 and self.rng.random() < self.eps:
            _, r, nc, f = self.rng.choice(buenos)
            return r, nc, f
        mx = max(b[0] for b in buenos)
        mejores = [b for b in buenos if b[0] == mx]
        if len(mejores) > 1:
            mm = max(self._mem(b[1], 1 - self.x[b[1]]) for b in mejores)
            mejores = [b for b in mejores if self._mem(b[1], 1 - self.x[b[1]]) == mm]
        _, r, nc, f = self.rng.choice(mejores)
        return r, nc, f

    def _siguiente_posicion(self, r):
        """Equivalente a saltar a un vecino en conflicto: un objeto cercano que explique el costo."""
        sobrepeso = self.pw > self.c
        for _ in range(8):
            q = r + self.rng.randint(-self.ventana, self.ventana)
            if q < self.lo or q >= self.hi:
                continue
            if (sobrepeso and self.x[q]) or (not sobrepeso and not self.x[q]):
                return q
        return r

    def _registrar_mejora(self):
        self.mejor_v = self.v
        self.mejor_nucleo = self.x[self.lo:self.hi]
        self.T = self.v + 1
        self.best_cost = self._costo(self.v, self.pw)
        self.mejoras += 1

    # ---------------------------------------------------------------- shell
    def _turno(self, shell):
        pos = shell["pos"]
        acciones = shell["recientes"]
        tocados = shell["tocados"]
        mejoro = False
        for _ in range(self.shell_budget):
            self.paso += 1
            costo_actual = self._costo(self.v, self.pw)
            eleccion = self._elegir(pos, costo_actual)
            if eleccion is None:
                break
            r, nc, f = eleccion
            escala = max(1.0, self.p[r] + self.lamrho * self.w[r])
            self._aprender(f, (costo_actual - nc) / escala)
            acciones.append(f)
            if len(acciones) > 5:
                acciones.pop(0)
            viejo = self.x[r]
            self._flip(r)
            if self.tabu_tenure > 0:
                self.tabu[(r, viejo)] = self.paso + self.tabu_tenure
            self._mem_add(r, 1 - viejo, self.reward)
            if nc != costo_actual:
                self._mem_add(r, viejo, -self.penalty)
            tocados.append((r, 1 - viejo))
            if nc < self.best_cost:
                self.best_cost = nc
            if self._meta():
                self._registrar_mejora()
                mejoro = True
            pos = self._siguiente_posicion(r)
        shell["pos"] = pos
        return mejoro

    def _muerte(self, shell, costo_ini, costo_fin):
        self.muertes += 1
        if costo_fin >= costo_ini:
            for edad, f in enumerate(reversed(shell["recientes"][-3:])):
                self._aprender(f, -self.death_penalty * (0.5 ** edad))
        if self.h not in self.fallos:
            self.fallos.add(self.h)
            for r, estado in shell["tocados"]:
                self._mem_add(r, estado, -self.penalty)
        return {"pos": shell["pos"], "recientes": [], "tocados": []}

    def _parasito(self):
        self.parasitos += 1
        if self.restaurar:
            self._restaurar_mejor()
        centro = self.k + int(self.rng.gauss(0, (self.hi - self.lo) / 6))
        centro = min(self.hi - 1, max(self.lo, centro))
        a = max(self.lo, centro - self.radio_parasito)
        b = min(self.hi, centro + self.radio_parasito + 1)
        for r in range(a, b):
            self._mem_add(r, self.x[r], -self.penalty)
            if self.rng.random() < 0.5:
                self._flip(r)

    def _restaurar_mejor(self):
        for j, bit in enumerate(self.mejor_nucleo):
            r = self.lo + j
            if self.x[r] != bit:
                self._flip(r)

    # ----------------------------------------------------------------- solve
    def resolver(self, max_ciclos=4000, paciencia=1500, tiempo_max=None):
        t0 = time.perf_counter()
        centro = self.k
        shells = []
        for _ in range(self.shell_count):
            pos = min(self.hi - 1, max(self.lo, centro + self.rng.randint(-self.ventana, self.ventana)))
            shells.append({"pos": pos, "recientes": [], "tocados": []})
        estanc = 0
        sin_mejora = 0
        ciclos = 0
        for ciclos in range(1, max_ciclos + 1):
            if tiempo_max is not None and time.perf_counter() - t0 >= tiempo_max:
                break
            mejoro_ciclo = False
            for i in range(self.shell_count):
                costo_ini = self._costo(self.v, self.pw)
                if self._turno(shells[i]):
                    mejoro_ciclo = True
                costo_fin = self._costo(self.v, self.pw)
                shells[i] = self._muerte(shells[i], costo_ini, costo_fin)
            if mejoro_ciclo:
                estanc = 0
                sin_mejora = 0
            else:
                estanc += 1
                sin_mejora += 1
                for sh in shells:
                    r = sh["pos"]
                    self._mem_add(r, self.x[r], -self.penalty)
            if estanc >= self.max_estancamiento:
                self._parasito()
                estanc = 0
            if sin_mejora >= paciencia:
                break
        # reconstruir solucion en el orden original
        self._restaurar_mejor()
        sol = [0] * self.n
        for r in range(self.n):
            if self.x[r]:
                sol[self.orden[r]] = 1
        info = {"valor": self.mejor_v, "ciclos": ciclos, "mejoras": self.mejoras,
                "muertes": self.muertes, "parasitos": self.parasitos,
                "movimientos": self.movs, "tiempo": time.perf_counter() - t0}
        return sol, info


def nsp(inst, semilla=0, max_ciclos=4000, paciencia=1500, tiempo_max=None, **params):
    """Interfaz: devuelve (x en el orden original como lista de 0/1, info)."""
    return NSPMochila(inst, semilla=semilla, **params).resolver(
        max_ciclos=max_ciclos, paciencia=paciencia, tiempo_max=tiempo_max)
