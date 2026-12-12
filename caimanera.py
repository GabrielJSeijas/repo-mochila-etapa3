"""
CAIMANERA -- metaheuristica de futbol callejero para la mochila 0/1
Universidad Simon Bolivar - CI5652 Diseno de Algoritmos II

Inspiracion: la caimanera de barrio. Un equipo (la mochila) tiene titulares (los objetos que
van) y suplentes (los que no). En cada "caimanera" se juntan unos pocos titulares y unos pocos
suplentes -- la mitad de la zona de la cancha donde esta la jugada y la otra mitad de cualquier
parte, como pasa cuando alguien trae un amigo -- y entre todos se busca la mejor de TODAS las
alineaciones posibles (2^(2*por_lado)). Se queda en cancha la de mayor rendimiento que cabe en
el presupuesto (la capacidad); a igual rendimiento se prefiere la mas barata, porque el ahorro
sirve para la proxima caimanera. Cada vez que el rendimiento total sube es un gol. El partido
termina tras `minutos` caimaneras o cuando pasan `paciencia` caimaneras seguidas sin gol.

Uso:
    import mochila as mk
    from caimanera import Mochila, caimanera
    x, info = caimanera(Mochila(inst), semilla=0)

Funciona tanto con numpy (si esta instalado) como en Python puro (sin dependencias externas).
Para adaptar Caimanera a otro problema solo hay que implementar cuatro metodos en una clase:
`solucion_inicial()`, `valor(x)`, `convocar(x, rng, por_lado)` y `mejor_alineacion(x, jugadores, rng)`.
"""
import bisect
import heapq
import math
import random
import time

from mochila_e4 import a_vector_bool


class _Equipo(list):
    """Vector booleano interno con peso y valor cacheados en O(1)."""

    def __init__(self, seq, peso_total, valor_total):
        super().__init__(seq)
        self.peso_total = int(peso_total)
        self.valor_total = int(valor_total)

    def copy(self):
        return _Equipo(self, self.peso_total, self.valor_total)


# ===========================================================================
#  EL PROBLEMA: lo unico que cambia de un problema a otro
# ===========================================================================
class Mochila:
    """
    Metodos que Caimanera le pide al problema:

      solucion_inicial()                  equipo armado por el tecnico (voraz por razon p/w)
      valor(x)                            rendimiento del equipo (suma de valores)
      convocar(x, rng, por_lado)          escoge los jugadores de la caimanera
      mejor_alineacion(x, jugadores, rng) evalua las 2^m alineaciones de esos jugadores con el
                                          resto del equipo fijo y devuelve la mejor factible

    Internamente los objetos se ordenan por razon p/w decreciente (posicion 0 = el mas eficiente).
    """

    def __init__(self, inst, ancho=None, alcance=None, semilla=0):
        p_orig = [int(v) for v in inst.p]
        w_orig = [int(v) for v in inst.w]
        self.n = int(inst.n)
        self.c = int(inst.c)
        self.semilla = semilla

        # Orden decreciente por razon p_i / w_i (estable)
        self.orden = sorted(
            range(self.n),
            key=lambda i: -(float("inf") if w_orig[i] <= 0 else p_orig[i] / w_orig[i]),
        )
        self.p = [p_orig[i] for i in self.orden]
        self.w = [w_orig[i] for i in self.orden]

        # Objeto critico del voraz: el primero (entre los individuales factibles) que ya no cabe
        acum = 0
        self.k = self.n
        for i, wi in enumerate(self.w):
            if wi <= self.c:
                if acum + wi > self.c:
                    self.k = i
                    break
                acum += wi

        W = max(200, int(12 * math.sqrt(max(1, self.n))))
        self.lo = max(0, self.k - W // 2)
        self.hi = min(self.n, self.k + W // 2)
        ventana = max(1, self.hi - self.lo)
        self.ancho = float(ancho) if ancho is not None else max(8.0, ventana / 6.0)
        self.alcance = float(alcance) if alcance is not None else max(4.0, ventana / 20.0)

    # -- la plantilla inicial: voraz de mayor a menor razon valor/peso --------
    def solucion_inicial(self):
        x = [False] * self.n
        res = self.c
        peso_tot = 0
        valor_tot = 0
        for i, wi in enumerate(self.w):
            if wi <= res:
                x[i] = True
                res -= wi
                peso_tot += wi
                valor_tot += self.p[i]
        return _Equipo(x, peso_tot, valor_tot)

    def valor(self, x):
        if isinstance(x, _Equipo):
            return x.valor_total
        return sum(pi for pi, xi in zip(self.p, x) if xi)

    def peso(self, x):
        if isinstance(x, _Equipo):
            return x.peso_total
        return sum(wi for wi, xi in zip(self.w, x) if xi)

    # -- la convocatoria: mitad cercanos a `c`, mitad al azar -----------------
    def _sortear(self, grupo, cantidad, c, rng):
        """
        La mitad de `cantidad` por cercania a `c` con peso exp(-|i - c| / alcance)
        (muestreo ponderado sin reemplazo de Efraimidis-Spirakis en escala logaritmica,
        libre de underflow) y la otra mitad uniformemente al azar.
        """
        if len(grupo) <= cantidad:
            return list(grupo)
        cerca = cantidad - cantidad // 2
        alc = self.alcance
        cercanos = heapq.nsmallest(
            cerca,
            grupo,
            key=lambda i: math.log(-math.log(1.0 - (rng.random() or 1e-16))) + abs(i - c) / alc,
        )
        elegidos = set(cercanos)
        resto = [i for i in grupo if i not in elegidos]
        azar = rng.sample(resto, cantidad - cerca)
        return cercanos + azar

    def convocar(self, x, rng, por_lado):
        """
        1) Se sortea un punto `c = k + Normal(0, ancho)` cerca del objeto critico.
        2) Se convoca a `por_lado` titulares de la ventana en adelante: mitad cerca de `c`
           y mitad al azar (incluidos los objetos livianos de relleno del fondo).
        3) Los titulares convocados liberan un presupuesto B = holgura + peso(T).
        4) Se convoca a `por_lado` suplentes con peso <= B: mitad cerca de `c` y mitad al azar.
        """
        if self.n == 0 or por_lado <= 0:
            return []
        c = self.k + int(round(rng.gauss(0, self.ancho)))
        c = min(max(c, self.lo), self.hi - 1)

        titulares = [i for i in range(self.lo, self.n) if x[i]]
        dentro = self._sortear(titulares, por_lado, c, rng)

        B = self.c - self.peso(x) + sum(self.w[i] for i in dentro)
        suplentes = [i for i in range(self.n) if (not x[i]) and self.w[i] <= B]
        fuera = self._sortear(suplentes, por_lado, c, rng)

        return dentro + fuera

    # -- la caimanera: mejor de las 2^m alineaciones posibles -----------------
    def mejor_alineacion(self, x, jugadores, rng):
        """
        Resuelve exactamente el subproblema sobre los m jugadores convocados (2^m alineaciones)
        con el resto del equipo fijo.
        Gana la alineacion factible (peso <= B) de mayor valor; si empatan, la mas barata
        (menor peso); si aun empatan, se sortea uniformemente al azar.
        Usa Meet-in-the-Middle exacto sobre las dos mitades (2^(m/2) + 2^(m/2)) para evaluar
        las 2^14 = 16384 alineaciones en fracciones de milisegundo incluso sin numpy.
        """
        m = len(jugadores)
        if m == 0:
            return x.copy()

        w_lib = sum(self.w[i] for i in jugadores if x[i])
        p_lib = sum(self.p[i] for i in jugadores if x[i])
        peso_fijo = self.peso(x) - w_lib
        valor_fijo = self.valor(x) - p_lib
        res = self.c - peso_fijo                         # presupuesto B disponible para estos m

        wj = [self.w[i] for i in jugadores]
        pj = [self.p[i] for i in jugadores]
        m1 = m // 2

        # Mitad derecha: enumerar subconjuntos factibles y comprimir frontera de Pareto
        der = [(0, 0, 0)]
        for b in range(m1, m):
            wb, pb, bit = wj[b], pj[b], 1 << b
            der += [(wt + wb, val + pb, msk | bit) for wt, val, msk in der if wt + wb <= res]
        der.sort(key=lambda t: (t[0], -t[1]))

        pw, pv, pm = [], [], []
        max_v = -1
        for wt, val, msk in der:
            if val > max_v:
                max_v = val
                pw.append(wt)
                pv.append(val)
                pm.append([msk])
            elif val == max_v and wt == pw[-1]:
                pm[-1].append(msk)

        # Mitad izquierda: enumerar subconjuntos factibles y cruzar con la mejor pareja derecha
        izq = [(0, 0, 0)]
        for b in range(m1):
            wb, pb, bit = wj[b], pj[b], 1 << b
            izq += [(wt + wb, val + pb, msk | bit) for wt, val, msk in izq if wt + wb <= res]

        mejor_v = -1
        mejor_w = res + 1
        empatados = []
        for wl, vl, ml in izq:
            idx = bisect.bisect_right(pw, res - wl) - 1
            tot_v = vl + pv[idx]
            tot_w = wl + pw[idx]
            if tot_v > mejor_v or (tot_v == mejor_v and tot_w < mejor_w):
                mejor_v = tot_v
                mejor_w = tot_w
                empatados = [(ml, pm[idx])]
            elif tot_v == mejor_v and tot_w == mejor_w:
                empatados.append((ml, pm[idx]))

        if len(empatados) == 1 and len(empatados[0][1]) == 1:
            ganadora = empatados[0][0] | empatados[0][1][0]
        else:
            todas = [ml | mr for ml, mrs in empatados for mr in mrs]
            ganadora = todas[rng.randrange(len(todas))]

        y = list(x)
        for b, idx_jugador in enumerate(jugadores):
            y[idx_jugador] = bool((ganadora >> b) & 1)
        return _Equipo(y, peso_fijo + mejor_w, valor_fijo + mejor_v)

    def a_original(self, x):
        xo = [False] * self.n
        for pos_ranking, idx_orig in enumerate(self.orden):
            xo[idx_orig] = bool(x[pos_ranking])
        return a_vector_bool(xo)


# ===========================================================================
#  EL PARTIDO: no depende del problema
# ===========================================================================
def caimanera(problema, semilla=0, por_lado=7, minutos=20000, paciencia=3000, tiempo_max=None):
    """
    Ejecuta la metaheuristica Caimanera sobre cualquier problema que implemente:
    `solucion_inicial()`, `valor(x)`, `convocar(x, rng, por_lado)` y
    `mejor_alineacion(x, jugadores, rng)`.

    Parametros:
      por_lado    titulares y suplentes convocados por caimanera (7 -> 14 jugadores, 2^14 = 16384)
      minutos     tope maximo de caimaneras
      paciencia   caimaneras seguidas sin gol antes del pitazo final
      tiempo_max  limite opcional de tiempo en segundos
    """
    t0 = time.perf_counter()
    rng = random.Random(semilla)
    x = problema.solucion_inicial()
    f = problema.valor(x)
    marcador = [(0, f)]                      # (minuto, valor) de cada gol
    sin_gol = 0
    minuto = 0

    while minuto < minutos and sin_gol < paciencia:
        if tiempo_max is not None and time.perf_counter() - t0 > tiempo_max:
            break
        minuto += 1
        jugadores = problema.convocar(x, rng, por_lado)
        if not jugadores:
            break
        x = problema.mejor_alineacion(x, jugadores, rng)
        nf = problema.valor(x)
        if nf > f:                           # gol!
            f = nf
            sin_gol = 0
            marcador.append((minuto, f))
        else:
            sin_gol += 1

    salida = problema.a_original(x) if hasattr(problema, "a_original") else x
    info = dict(
        valor=f,
        minutos=minuto,
        goles=len(marcador) - 1,
        marcador=marcador,
        tiempo=time.perf_counter() - t0,
    )
    return salida, info


if __name__ == "__main__":
    import mochila as mk

    rng_demo = random.Random(42)
    n_demo = 300
    w_demo = [rng_demo.randint(10, 1000) for _ in range(n_demo)]
    p_demo = [wi + 100 for wi in w_demo]  # fuertemente correlacionada (dificil para voraz)
    inst_demo = mk.Instancia("demo_fuerte_300", p_demo, w_demo, sum(w_demo) // 2)

    prob = Mochila(inst_demo, semilla=0)
    x_voraz = prob.a_original(prob.solucion_inicial())
    x_opt = mk.exacto_pd(inst_demo)
    x_caim, info = caimanera(prob, semilla=0)

    print("=== Demostracion rapida de Caimanera (Mochila 0/1) ===")
    print(f"Instancia: {inst_demo.nombre} (n={inst_demo.n}, capacidad={inst_demo.c})")
    print(f"Valor inicial (voraz): {mk.valor(inst_demo, x_voraz)}")
    print(f"Valor Caimanera:       {info['valor']}  (peso={mk.peso(inst_demo, x_caim)}/{inst_demo.c})")
    print(f"Optimo exacto:         {mk.valor(inst_demo, x_opt)}")
    print(f"Goles: {info['goles']} | Caimaneras jugadas: {info['minutos']} | Tiempo: {info['tiempo']:.3f}s")
    print(f"Marcador (minuto -> valor): {info['marcador']}")
