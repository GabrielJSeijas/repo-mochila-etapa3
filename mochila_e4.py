"""
Problema de la mochila 0/1 -- CI5652 Diseno de Algoritmos II, Proyecto.

Contiene:
  * lectura de instancias (formato de Ortega "instances_01_KP" y formato de Pisinger 2005)
  * solucion exacta por programacion dinamica / reduccion LP + frontera de Pareto
  * heuristica voraz por razon valor/peso (con la correccion de 1/2-aproximacion)
  * busqueda local (vecindad AGREGAR + INTERCAMBIO 1-1, mejor vecino)
  * busqueda local iterada (perturbacion: sacar k objetos + rellenar sin ellos)

Funciona tanto con numpy (si esta instalado) como en Python puro (sin dependencias externas).
"""
import bisect
import math
import os
import random

try:
    import numpy as _np
except ImportError:
    _np = None


# ---------------------------------------------------------------------------
#  Compatibilidad ligera cuando numpy no esta instalado
# ---------------------------------------------------------------------------
class VectorBool(list):
    """Lista booleana compatible con operaciones basicas tipo numpy (copy, sum, any, ~, &)."""

    def copy(self):
        return VectorBool(super().copy())

    def sum(self):
        return sum(self)

    def any(self):
        return any(self)

    def __invert__(self):
        return VectorBool(not b for b in self)

    def __and__(self, otro):
        return VectorBool(a and b for a, b in zip(self, otro))


class VectorEntero(list):
    """Lista de enteros compatible con indexacion por mascara booleana y .sum()."""

    def copy(self):
        return VectorEntero(super().copy())

    def sum(self):
        return sum(self)

    def __getitem__(self, idx):
        if isinstance(idx, (int, slice)):
            res = super().__getitem__(idx)
            return VectorEntero(res) if isinstance(idx, slice) else res
        if idx and isinstance(idx[0], bool):
            return VectorEntero(v for v, b in zip(self, idx) if b)
        return VectorEntero(super().__getitem__(i) for i in idx)

    def __le__(self, c):
        return VectorBool(v <= c for v in self)


def a_vector_entero(seq):
    if _np is not None:
        return _np.asarray(seq, dtype=_np.int64)
    return VectorEntero(int(v) for v in seq)


def a_vector_bool(seq):
    if _np is not None:
        return _np.asarray(seq, dtype=bool)
    return VectorBool(bool(v) for v in seq)


def ceros_bool(n):
    if _np is not None:
        return _np.zeros(n, dtype=bool)
    return VectorBool([False] * n)


# ---------------------------------------------------------------------------
#  Instancias
# ---------------------------------------------------------------------------
class Instancia:
    def __init__(self, nombre, p, w, c, optimo=None):
        self.nombre = nombre
        self.p = a_vector_entero(p)
        self.w = a_vector_entero(w)
        self.c = int(c)
        self.n = len(self.p)
        self.optimo = optimo            # valor optimo conocido (si viene con el benchmark)


def leer_ortega(ruta, ruta_optimo=None, nombre=None):
    """Formato 'instances_01_KP': primera linea 'n c', luego 'p w' por objeto."""
    with open(ruta, encoding="utf-8") as fh:
        filas = [l.split() for l in fh if l.strip()]
    n, c = int(filas[0][0]), int(float(filas[0][1]))
    p = [int(float(a)) for a, _ in filas[1:n + 1]]
    w = [int(float(b)) for _, b in filas[1:n + 1]]
    opt = None
    if ruta_optimo is not None:
        with open(ruta_optimo, encoding="utf-8") as fh:
            opt = int(float(fh.read().split()[0]))
    if nombre is None:
        nombre = os.path.basename(ruta)
    return Instancia(nombre, p, w, c, opt)


def leer_pisinger(ruta, cuantas=None):
    """Formato de Pisinger (2005): varias instancias por archivo separadas por '-----'."""
    instancias, bloque = [], []
    with open(ruta, encoding="utf-8") as fh:
        for linea in fh:
            linea = linea.strip()
            if linea.startswith("-----"):
                if bloque:
                    instancias.append(_bloque_pisinger(bloque))
                    bloque = []
                    if cuantas and len(instancias) >= cuantas:
                        break
            elif linea:
                bloque.append(linea)
    if bloque and (not cuantas or len(instancias) < cuantas):
        instancias.append(_bloque_pisinger(bloque))
    return instancias


def _bloque_pisinger(b):
    nombre = b[0]
    n, c, z = int(b[1].split()[1]), int(b[2].split()[1]), int(b[3].split()[1])
    p, w = [], []
    for fila in b[5:5 + n]:
        _, pi, wi, _ = fila.split(",")
        p.append(int(pi))
        w.append(int(wi))
    return Instancia(nombre, p, w, c, z)


# ---------------------------------------------------------------------------
#  Utilidades
# ---------------------------------------------------------------------------
def _razon(pi, wi):
    return float("inf") if wi <= 0 else pi / wi


def _orden_por_razon(p_list, w_list):
    return sorted(range(len(p_list)), key=lambda i: -_razon(p_list[i], w_list[i]))


def valor(inst, x):
    if _np is not None and isinstance(x, _np.ndarray):
        return int(inst.p[x].sum())
    return int(sum(int(pi) for pi, xi in zip(inst.p, x) if xi))


def peso(inst, x):
    if _np is not None and isinstance(x, _np.ndarray):
        return int(inst.w[x].sum())
    return int(sum(int(wi) for wi, xi in zip(inst.w, x) if xi))


def es_factible(inst, x):
    return peso(inst, x) <= inst.c


def cota_dantzig(inst):
    """Cota superior de la relajacion lineal (Dantzig, 1957): voraz + fraccion del objeto critico."""
    p_list = [int(v) for v in inst.p]
    w_list = [int(v) for v in inst.w]
    orden = [i for i in _orden_por_razon(p_list, w_list) if w_list[i] <= inst.c]
    cap, tot = inst.c, 0.0
    for i in orden:
        if w_list[i] <= cap:
            cap -= w_list[i]
            tot += p_list[i]
        else:
            tot += p_list[i] * cap / w_list[i]
            break
    return math.floor(tot)


# ---------------------------------------------------------------------------
#  1) Solucion exacta: programacion dinamica
# ---------------------------------------------------------------------------
def exacto_pd(inst):
    """
    Resuelve exactamente la instancia de la mochila 0/1.
    Si numpy esta disponible y n*c es pequeno, usa la tabla clasica O(n*c) empaquetada en bits;
    en Python puro (o capacidades grandes) aplica fijacion exacta por cotas LP de Dantzig y
    programacion dinamica sobre la frontera de Pareto (Nemhauser-Ullmann).
    """
    n, c = inst.n, inst.c
    if _np is not None and n * (c + 1) <= 80_000_000:
        F = _np.zeros(c + 1, dtype=_np.int64)
        tomo = _np.zeros((n, (c + 1 + 7) // 8), dtype=_np.uint8)
        for k in range(n):
            wk, pk = int(inst.w[k]), int(inst.p[k])
            if wk > c:
                continue
            cand = F[:c + 1 - wk] + pk
            mejora = cand > F[wk:]
            bits = _np.zeros(c + 1, dtype=bool)
            bits[wk:] = mejora
            F[wk:] = _np.where(mejora, cand, F[wk:])
            tomo[k] = _np.packbits(bits)
        x = _np.zeros(n, dtype=bool)
        r = c
        for k in range(n - 1, -1, -1):
            if (tomo[k, r >> 3] >> (7 - (r & 7))) & 1:
                x[k] = True
                r -= int(inst.w[k])
        return x

    p_list = [int(v) for v in inst.p]
    w_list = [int(v) for v in inst.w]
    orden = [i for i in _orden_por_razon(p_list, w_list) if w_list[i] <= c]
    m = len(orden)
    if m == 0:
        return ceros_bool(n)

    po = [p_list[i] for i in orden]
    wo = [w_list[i] for i in orden]
    pre_w = [0] * (m + 1)
    pre_p = [0] * (m + 1)
    for idx in range(m):
        pre_w[idx + 1] = pre_w[idx] + wo[idx]
        pre_p[idx + 1] = pre_p[idx] + po[idx]

    if pre_w[m] <= c:
        x = [False] * n
        for i in orden:
            x[i] = True
        return a_vector_bool(x)

    # Cota inferior inicial: voraz + busqueda local 1-1
    xg = [False] * m
    cap = c
    mejor_v = 0
    for idx in range(m):
        if wo[idx] <= cap:
            xg[idx] = True
            cap -= wo[idx]
            mejor_v += po[idx]
    j_max = max(range(m), key=lambda idx: po[idx])
    if po[j_max] > mejor_v:
        xg = [idx == j_max for idx in range(m)]
        cap = c - wo[j_max]
        mejor_v = po[j_max]

    while cap > 0:
        dentro = [i for i in range(m) if xg[i]]
        fuera = [j for j in range(m) if not xg[j]]
        mejor_d, bi, bj = 0, -1, -1
        for j in fuera:
            if wo[j] <= cap and po[j] > mejor_d:
                mejor_d, bi, bj = po[j], -1, j
        if dentro and fuera:
            fw = sorted(fuera, key=lambda j: wo[j])
            fws = [wo[j] for j in fw]
            pm, pj = [], []
            mv, mj = -1, -1
            for j in fw:
                if po[j] > mv:
                    mv, mj = po[j], j
                pm.append(mv)
                pj.append(mj)
            for i in dentro:
                pos = bisect.bisect_right(fws, cap + wo[i]) - 1
                if pos >= 0 and pm[pos] - po[i] > mejor_d:
                    mejor_d, bi, bj = pm[pos] - po[i], i, pj[pos]
        if mejor_d <= 0:
            break
        if bi >= 0:
            xg[bi] = False
            cap += wo[bi]
        xg[bj] = True
        cap -= wo[bj]
        mejor_v += mejor_d

    k = bisect.bisect_right(pre_w, c) - 1
    cota_lp = pre_p[k] + ((c - pre_w[k]) * po[k] // wo[k] if wo[k] > 0 else 0)
    if mejor_v >= cota_lp:
        x = [False] * n
        for idx in range(m):
            if xg[idx]:
                x[orden[idx]] = True
        return a_vector_bool(x)

    def lp_desde_k(extra):
        objetivo = c + extra
        if objetivo >= pre_w[m]:
            return pre_p[m] - pre_p[k]
        j = bisect.bisect_right(pre_w, objetivo, k, m + 1) - 1
        val = pre_p[j] - pre_p[k]
        if j < m and wo[j] > 0:
            val += ((objetivo - pre_w[j]) * po[j]) // wo[j]
        return val

    def lp_prefijo(cap_rem):
        j = bisect.bisect_right(pre_w, cap_rem, 0, k + 1) - 1
        val = pre_p[j]
        if j < m and wo[j] > 0:
            val += ((cap_rem - pre_w[j]) * po[j]) // wo[j]
        return val

    fijo_uno, libres = [], []
    base_p, base_w = 0, 0
    for i in range(k):
        if (pre_p[k] - po[i]) + lp_desde_k(wo[i]) <= mejor_v:
            fijo_uno.append(i)
            base_p += po[i]
            base_w += wo[i]
        else:
            libres.append(i)
    for j in range(k, m):
        if po[j] + lp_prefijo(c - wo[j]) > mejor_v:
            libres.append(j)

    cap_libre = c - base_w
    L = len(libres)
    lw = [wo[idx] for idx in libres]
    lp = [po[idx] for idx in libres]
    lpre_w = [0] * (L + 1)
    lpre_p = [0] * (L + 1)
    for t in range(L):
        lpre_w[t + 1] = lpre_w[t] + lw[t]
        lpre_p[t + 1] = lpre_p[t] + lp[t]

    def cota_resto(pos, rem_c):
        if pos >= L or rem_c <= 0:
            return 0
        objetivo = lpre_w[pos] + rem_c
        if objetivo >= lpre_w[L]:
            return lpre_p[L] - lpre_p[pos]
        j = bisect.bisect_right(lpre_w, objetivo, pos, L + 1) - 1
        val = lpre_p[j] - lpre_p[pos]
        if j < L and lw[j] > 0:
            val += ((objetivo - lpre_w[j]) * lp[j]) // lw[j]
        return val

    meta_libre = mejor_v - base_p
    mejor_mascara = None
    estados = [(0, 0, 0)]
    for t in range(L):
        wi, pi, bit = lw[t], lp[t], 1 << t
        nuevos = [(wt + wi, val + pi, msk | bit) for wt, val, msk in estados if wt + wi <= cap_libre]
        mezcla = []
        a, b, la, lb = 0, 0, len(estados), len(nuevos)
        max_v = -1
        sig = t + 1
        while a < la or b < lb:
            if b >= lb or (a < la and estados[a][0] <= nuevos[b][0]):
                st = estados[a]
                a += 1
            else:
                st = nuevos[b]
                b += 1
            if st[1] > max_v:
                max_v = st[1]
                if st[1] > meta_libre:
                    meta_libre = st[1]
                    mejor_mascara = st[2]
                if st[1] + cota_resto(sig, cap_libre - st[0]) > meta_libre:
                    mezcla.append(st)
        estados = mezcla

    x = [False] * n
    if mejor_mascara is None:
        for idx in range(m):
            if xg[idx]:
                x[orden[idx]] = True
    else:
        for i in fijo_uno:
            x[orden[i]] = True
        for t, idx in enumerate(libres):
            if (mejor_mascara >> t) & 1:
                x[orden[idx]] = True
    return a_vector_bool(x)


# ---------------------------------------------------------------------------
#  2) Heuristica especializada: voraz por razon valor/peso
# ---------------------------------------------------------------------------
def voraz(inst):
    """
    Ordena por p_i/w_i decreciente y agrega cada objeto que todavia quepa.
    Al final compara con la mejor solucion de un solo objeto (1/2-aproximacion).
    """
    p_list = [int(v) for v in inst.p]
    w_list = [int(v) for v in inst.w]
    orden = _orden_por_razon(p_list, w_list)
    x = [False] * inst.n
    cap = inst.c
    val = 0
    for i in orden:
        if w_list[i] <= cap:
            x[i] = True
            cap -= w_list[i]
            val += p_list[i]
    caben = [i for i in range(inst.n) if w_list[i] <= inst.c]
    if caben:
        j = max(caben, key=lambda i: p_list[i])
        if p_list[j] > val:
            x = [False] * inst.n
            x[j] = True
    return a_vector_bool(x)


# ---------------------------------------------------------------------------
#  3) Busqueda local: vecindad AGREGAR + INTERCAMBIO(1,1), mejor vecino
# ---------------------------------------------------------------------------
def mejor_vecino(inst, x):
    """
    Devuelve (delta, i, j) del mejor vecino de x, o None si ninguno mejora.
      AGREGAR(j):       x_j = 0 -> 1, si w_j <= residual              delta = p_j
      INTERCAMBIO(i,j): x_i = 1 -> 0 y x_j = 0 -> 1, si w_j - w_i <= residual
                                                                       delta = p_j - p_i
    (i = -1 indica un movimiento AGREGAR)
    """
    p_list = [int(v) for v in inst.p]
    w_list = [int(v) for v in inst.w]
    dentro = [i for i, xi in enumerate(x) if xi]
    fuera = [j for j, xj in enumerate(x) if not xj]
    if not fuera:
        return None
    res = inst.c - sum(w_list[i] for i in dentro)
    mejor_d, mejor_i, mejor_j = 0, None, None

    # AGREGAR
    for j in fuera:
        if w_list[j] <= res and p_list[j] > mejor_d:
            mejor_d, mejor_i, mejor_j = p_list[j], -1, j

    # INTERCAMBIO 1-1 en O(n log n) ordenando suplentes por peso
    if dentro:
        fuera_ord = sorted(fuera, key=lambda j: w_list[j])
        pesos_f = [w_list[j] for j in fuera_ord]
        pref_p, pref_j = [], []
        mv, mj = -1, -1
        for j in fuera_ord:
            if p_list[j] > mv:
                mv, mj = p_list[j], j
            pref_p.append(mv)
            pref_j.append(mj)
        for i in dentro:
            pos = bisect.bisect_right(pesos_f, res + w_list[i]) - 1
            if pos >= 0:
                delta = pref_p[pos] - p_list[i]
                if delta > mejor_d:
                    mejor_d, mejor_i, mejor_j = delta, i, pref_j[pos]

    return (mejor_d, mejor_i, mejor_j) if mejor_d > 0 else None


def busqueda_local(inst, x, max_pasos=10**7):
    p_list = [int(v) for v in inst.p]
    w_list = [int(v) for v in inst.w]
    actual = [bool(xi) for xi in x]
    res = inst.c - sum(w_list[i] for i, xi in enumerate(actual) if xi)
    pasos = 0
    while pasos < max_pasos:
        dentro = [i for i, xi in enumerate(actual) if xi]
        fuera = [j for j, xj in enumerate(actual) if not xj]
        if not fuera:
            break
        mejor_d, bi, bj = 0, -1, -1
        for j in fuera:
            if w_list[j] <= res and p_list[j] > mejor_d:
                mejor_d, bi, bj = p_list[j], -1, j
        if dentro:
            fuera_ord = sorted(fuera, key=lambda j: w_list[j])
            pesos_f = [w_list[j] for j in fuera_ord]
            pref_p, pref_j = [], []
            mv, mj = -1, -1
            for j in fuera_ord:
                if p_list[j] > mv:
                    mv, mj = p_list[j], j
                pref_p.append(mv)
                pref_j.append(mj)
            for i in dentro:
                pos = bisect.bisect_right(pesos_f, res + w_list[i]) - 1
                if pos >= 0 and pref_p[pos] - p_list[i] > mejor_d:
                    mejor_d, bi, bj = pref_p[pos] - p_list[i], i, pref_j[pos]
        if mejor_d <= 0:
            break
        if bi >= 0:
            actual[bi] = False
            res += w_list[bi]
        actual[bj] = True
        res -= w_list[bj]
        pasos += 1
    return a_vector_bool(actual), pasos


# ---------------------------------------------------------------------------
#  4) Busqueda local iterada
# ---------------------------------------------------------------------------
def perturbar(inst, x, k, rng, _orden=None):
    """
    Saca k objetos de la mochila escogidos al azar y rellena con el voraz por razon,
    pero sin permitir volver a meter los k objetos sacados (memoria de corto plazo).
    """
    w_list = [int(v) for v in inst.w]
    p_list = [int(v) for v in inst.p]
    y = [bool(xi) for xi in x]
    dentro = [i for i, xi in enumerate(y) if xi]
    if not dentro:
        return a_vector_bool(y)
    k = min(k, len(dentro))
    sacados = set(rng.sample(dentro, k))
    for i in sacados:
        y[i] = False
    cap = inst.c - sum(w_list[i] for i, yi in enumerate(y) if yi)
    orden = _orden if _orden is not None else _orden_por_razon(p_list, w_list)
    for i in orden:
        if not y[i] and i not in sacados and w_list[i] <= cap:
            y[i] = True
            cap -= w_list[i]
    return a_vector_bool(y)


def ils(inst, semilla=0, max_iter=200, max_sin_mejora=100, fuerza=0.05):
    """
    Busqueda Local Iterada (ILS):
      S0  <- voraz;  S* <- BL(S0)
      repetir
         S'  <- perturbar(S*)
         S'* <- BL(S')
         S*  <- S'* si f(S'*) >= f(S*)
      hasta max_iter iteraciones, max_sin_mejora sin mejorar la mejor, o alcanzar la cota de Dantzig.
    """
    rng = random.Random(semilla)
    cota = cota_dantzig(inst)
    orden = _orden_por_razon([int(v) for v in inst.p], [int(v) for v in inst.w])
    s, _ = busqueda_local(inst, voraz(inst))
    mejor = s.copy()
    fmejor = valor(inst, s)
    fs = fmejor
    sin_mejora, it = 0, 0
    while it < max_iter and sin_mejora < max_sin_mejora and fmejor < cota:
        it += 1
        n_dentro = int(s.sum())
        kmax = max(2, math.ceil(fuerza * n_dentro))
        k = rng.randint(1, kmax)
        s2, _ = busqueda_local(inst, perturbar(inst, s, k, rng, _orden=orden))
        f2 = valor(inst, s2)
        if f2 >= fs:
            s, fs = s2, f2
        if f2 > fmejor:
            mejor, fmejor, sin_mejora = s2.copy(), f2, 0
        else:
            sin_mejora += 1
    return mejor, it
