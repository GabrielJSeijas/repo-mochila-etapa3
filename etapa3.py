"""
Problema de la mochila 0/1 -- CI5652 Diseno de Algoritmos II, Proyecto (Tercer corte).

Algoritmos nuevos de esta entrega (usan las utilidades de mochila.py y etapa2.py):
  * memetico            algoritmo genetico donde la recombinacion usa k >= 3 padres y cada hijo
                        (despues de repararse) pasa por una busqueda local acotada
  * dispersa            busqueda dispersa sobre el memetico: conjunto de referencia que mezcla
                        calidad y diversidad (distancia de Hamming), recombinacion de
                        subconjuntos de k >= 3 puntos y re-enlazado de caminos sobre un
                        porcentaje de los pares de puntos de referencia en cada generacion
  * hormigas            optimizacion por colonia de hormigas (MAX-MIN): feromona por objeto,
                        heuristica p_i / w_i, construccion vectorizada, busqueda local sobre la
                        mejor hormiga y deposito de la mejor global

Todas reciben `limite` (segundos; por defecto mochila.TIMEOUT = 10 min) y, si se acaba el
tiempo, devuelven la mejor solucion encontrada hasta ese momento.  Todas devuelven
(x, info), donde x es un vector booleano factible e info un diccionario con contadores.
"""
import random
import time

import numpy as np

import etapa2 as e2
import mochila as m


def _ahora():
    return time.perf_counter()


# ---------------------------------------------------------------------------
#  Piezas comunes
# ---------------------------------------------------------------------------
def _bl(inst, x, ordw, pasos, fin):
    """Busqueda local de mochila.py (mejor vecino), pero acotada a `pasos` movimientos."""
    x = x.copy()
    k = 0
    while k < pasos and _ahora() <= fin:
        mov = m.mejor_vecino(inst, x, ordw)
        if mov is None:
            break
        _, i, j = mov
        if i >= 0:
            x[i] = False
        x[j] = True
        k += 1
    return x


def _llenar(inst, orden, w):
    """
    Recorre los objetos en el orden dado y mete cada uno que todavia quepa (el resultado es una
    solucion maximal).  Vectorizado: primero el prefijo que cabe completo; despues, mientras
    quede algun objeto que quepa, se mete el mayor prefijo (en el orden) de los que caben.
    """
    c = inst.c
    wo = w[orden]
    cw = np.cumsum(wo)
    k = int(np.searchsorted(cw, c, side="right"))
    xs = np.zeros(len(orden), dtype=bool)
    xs[:k] = True
    r = c - (cw[k - 1] if k else 0)
    while True:
        cand = ~xs & (wo <= r)
        if not cand.any():
            break
        idx = np.flatnonzero(cand)
        cs = np.cumsum(wo[idx])
        j = max(1, int(np.searchsorted(cs, r, side="right")))
        xs[idx[:j]] = True
        r -= cs[j - 1]
    x = np.empty(len(orden), dtype=bool)
    x[orden] = xs
    return x


def distancia(a, b):
    """Distancia de Hamming entre dos soluciones: cuantos objetos estan en una y no en la otra."""
    return int(np.count_nonzero(a != b))


def _matriz_distancias(X):
    """Distancias de Hamming de todos contra todos (X: lista de vectores booleanos)."""
    M = np.array(X, dtype=np.float32)
    s = M.sum(axis=1)
    return np.maximum(s[:, None] + s[None, :] - 2.0 * (M @ M.T), 0.0)


def recombinar(padres, operador, rng):
    """
    Recombinacion de k >= 3 padres (vectores booleanos de largo n), antes de reparar.
      "escaneo": cada posicion la hereda un padre escogido al azar (cruce uniforme de k padres;
                 es 'surtido': cualquier combinacion de los genes de los padres es posible).
      "voto":    cada posicion toma el valor que tenga la mayoria de los padres, y los empates
                 se resuelven al azar (mas intensificacion: el hijo se parece mas al 'consenso').
    En ambos casos el operador es respetuoso: lo que tienen en comun todos los padres se conserva.
    """
    P = np.array(padres)
    k, n = P.shape
    if operador == "voto":
        v = P.sum(axis=0, dtype=np.int32) * 2
        hijo = v > k
        emp = v == k
        if emp.any():
            hijo[emp] = rng.random(int(emp.sum())) < 0.5
        return hijo
    sel = rng.integers(k, size=n)
    return P[sel, np.arange(n)]


def _mutar(h, pm, rng):
    k = rng.binomial(len(h), pm)
    if k:
        pos = rng.integers(len(h), size=k)
        h[pos] = ~h[pos]
    return h


def _poblacion_inicial(inst, rep, rng, tam):
    """Cadenas aleatorias reparadas, con P[bit = 1] = u * c / suma(w), u ~ U(0, 1) (como en el genetico)."""
    q = min(1.0, inst.c / float(inst.w.sum()))
    return [rep(rng.random(inst.n) < q * rng.random()) for _ in range(tam)]


# ---------------------------------------------------------------------------
#  1) Algoritmo memetico
# ---------------------------------------------------------------------------
def memetico(inst, semilla=0, tam_pob=30, padres=3, operador="escaneo", prob_mut=None,
             pasos_bl=10, elite=2, max_gen=200, max_sin_mejora=30, limite=None):
    """
    Algoritmo memetico (Clase 10) = genetico de etapa2.genetico con dos cambios:
      (1) recombinacion de `padres` >= 3 padres (torneo binario para cada uno) que produce UN
          hijo por llamada (ver recombinar);
      (2) metodo de mejora: despues de reparar (Chu-Beasley) cada hijo recibe una busqueda local
          (AGREGAR + INTERCAMBIO 1-1, mejor vecino) de a lo sumo `pasos_bl` movimientos
          (evolucion lamarckiana: el hijo mejorado reemplaza al hijo original).
    Poblacion inicial: cadenas reparadas y mejoradas.  Mutacion bit a bit (prob_mut, por defecto
    2/n) antes de reparar.  Reemplazo generacional con `elite` individuos que pasan directo.
    Para: max_gen generaciones, max_sin_mejora sin mejorar, cota de Dantzig o tiempo.
    """
    rng = np.random.default_rng(semilla)
    fin = m._fin(limite)
    n = inst.n
    pm = 2.0 / n if prob_mut is None else prob_mut
    cota = m.cota_dantzig(inst)
    rep = e2._Reparador(inst)
    ordw = np.argsort(inst.w, kind="stable")
    pob = [_bl(inst, x, ordw, pasos_bl, fin) for x in _poblacion_inicial(inst, rep, rng, tam_pob)]
    apt = np.array([m.valor(inst, x) for x in pob], dtype=float)
    b = int(np.argmax(apt))
    mejor, fmejor = pob[b].copy(), apt[b]
    gen = sin_mejora = 0

    def torneo():
        a, bb = rng.integers(len(pob), size=2)
        return pob[a] if apt[a] >= apt[bb] else pob[bb]

    while gen < max_gen and sin_mejora < max_sin_mejora and fmejor < cota and _ahora() <= fin:
        gen += 1
        orden = np.argsort(-apt)
        nueva = [pob[k] for k in orden[:elite]]
        while len(nueva) < tam_pob and _ahora() <= fin:
            h = recombinar([torneo() for _ in range(padres)], operador, rng)
            h = _mutar(h, pm, rng)
            nueva.append(_bl(inst, rep(h), ordw, pasos_bl, fin))
        if len(nueva) < tam_pob:                     # tiempo agotado a mitad de generacion
            nueva += [pob[k] for k in orden[:tam_pob - len(nueva)]]
        pob = nueva
        apt = np.array([m.valor(inst, x) for x in pob], dtype=float)
        b = int(np.argmax(apt))
        if apt[b] > fmejor:
            mejor, fmejor, sin_mejora = pob[b].copy(), apt[b], 0
        else:
            sin_mejora += 1
    return mejor, {"generaciones": gen}


# ---------------------------------------------------------------------------
#  2) Busqueda dispersa con re-enlazado de caminos
# ---------------------------------------------------------------------------
def reenlazar(inst, A, B, raz):
    """
    Re-enlazado de caminos (Clase 11) de la solucion inicial A hacia la guia B.
    Las posiciones donde A y B difieren se aplican una a una:
        - para cada AGREGAR (objeto de B que no esta en A) se prefiere el de mejor razon p/w,
        - para cada QUITAR (objeto de A que no esta en B) se prefiere el de peor razon p/w.
    En cada paso se hace el AGREGAR siguiente si cabe en la mochila y, si no, el QUITAR
    siguiente; asi todos los puntos del camino son factibles, y se permite pasar por
    soluciones peores.  Se devuelve el mejor punto INTERIOR del camino (ni A ni B), o None si A y B
    difieren en menos de 2 posiciones.
    """
    agregar = np.flatnonzero(B & ~A)
    quitar = np.flatnonzero(A & ~B)
    total = len(agregar) + len(quitar)
    if total < 2:
        return None
    agregar = agregar[np.argsort(-raz[agregar], kind="stable")].tolist()
    quitar = quitar[np.argsort(raz[quitar], kind="stable")].tolist()
    w, p = inst.w, inst.p
    W = m.peso(inst, A)
    V = m.valor(inst, A)
    mov, ia, ir = [], 0, 0
    mejor_v, mejor_k = None, 0
    c = inst.c
    while len(mov) < total - 1:                 # el ultimo paso llega a B: no es interior
        if ia < len(agregar) and W + w[agregar[ia]] <= c:
            i = agregar[ia]
            ia += 1
            W += w[i]
            V += p[i]
        elif ir < len(quitar):
            i = quitar[ir]
            ir += 1
            W -= w[i]
            V -= p[i]
        else:
            break
        mov.append(i)
        if mejor_v is None or V > mejor_v:
            mejor_v, mejor_k = V, len(mov)
    if not mejor_k:
        return None
    y = A.copy()
    y[mov[:mejor_k]] = ~y[mov[:mejor_k]]
    return y


def _actualizar_ref(cand, valores, n_elite, tam_ref):
    """
    Metodo de actualizacion del conjunto de referencia (Clase 11):
      * se quitan los duplicados exactos;
      * los `n_elite` mejores entran por calidad;
      * el resto (tam_ref - n_elite) entra por DIVERSIDAD: se agrega repetidamente el candidato
        cuya distancia de Hamming minima a los ya escogidos sea la mayor (max-min).
    Devuelve los indices (en `cand`) de los escogidos.
    """
    vistos, unicos = set(), []
    for k in sorted(range(len(cand)), key=lambda k: -valores[k]):
        clave = cand[k].tobytes()
        if clave not in vistos:
            vistos.add(clave)
            unicos.append(k)
    escog = unicos[:n_elite]
    resto = unicos[n_elite:]
    if resto and len(escog) < tam_ref:
        D = _matriz_distancias([cand[k] for k in unicos])
        pos = {k: t for t, k in enumerate(unicos)}
        dmin = {k: min(D[pos[k], pos[s]] for s in escog) for k in resto}
        while resto and len(escog) < tam_ref:
            nuevo = max(resto, key=lambda k: dmin[k])
            escog.append(nuevo)
            resto.remove(nuevo)
            for k in resto:
                dmin[k] = min(dmin[k], D[pos[k], pos[nuevo]])
    return escog


def dispersa(inst, semilla=0, tam_ref=10, n_elite=5, padres=3, n_sub=10, pct_pr=0.3,
             operador="escaneo", pasos_bl=10, max_gen=100, max_sin_mejora=15, limite=None):
    """
    Busqueda dispersa (Clase 11) construida sobre el memetico:
      generacion pro-diversidad: 4*tam_ref cadenas aleatorias reparadas y mejoradas con la
         busqueda local acotada (pasos_bl);
      conjunto de referencia (tam_ref puntos): n_elite mejores + los mas diversos (max-min de la
         distancia de Hamming, ver _actualizar_ref);
      en cada generacion:
         - construccion de subconjuntos: n_sub subconjuntos de `padres` >= 3 puntos de referencia
           al azar, combinados con la misma recombinacion multi-padre del memetico (+ reparacion
           + busqueda local);
         - re-enlazado de caminos para el pct_pr (0..1) de los pares de puntos de referencia,
           escogidos al azar y en direccion aleatoria (A -> B o B -> A): el mejor punto
           interior del camino se mejora con la busqueda local;
         - actualizacion del conjunto de referencia con los puntos viejos y los nuevos;
      si el conjunto de referencia no cambia, se reconstruye: se conservan los n_elite mejores y
         el resto se vuelve a generar con la generacion pro-diversidad (en lugar de reiniciar todo).
    Para: max_gen generaciones, max_sin_mejora sin mejorar la mejor solucion, cota de Dantzig o tiempo.
    """
    rng = np.random.default_rng(semilla)
    rpy = random.Random(semilla)
    fin = m._fin(limite)
    n = inst.n
    cota = m.cota_dantzig(inst)
    rep = e2._Reparador(inst)
    raz = m.razon(inst)
    ordw = np.argsort(inst.w, kind="stable")
    pm = 2.0 / n

    def mejorar(x):
        return _bl(inst, x, ordw, pasos_bl, fin)

    def diversificar(k):
        return [mejorar(x) for x in _poblacion_inicial(inst, rep, rng, k)]

    cand = diversificar(4 * tam_ref)
    val = [m.valor(inst, x) for x in cand]
    sel = _actualizar_ref(cand, val, n_elite, tam_ref)
    ref = [cand[k] for k in sel]
    fref = [val[k] for k in sel]
    b = int(np.argmax(fref))
    mejor, fmejor = ref[b].copy(), fref[b]
    gen = sin_mejora = n_pr = reinicios = 0
    while gen < max_gen and sin_mejora < max_sin_mejora and fmejor < cota and _ahora() <= fin:
        gen += 1
        nuevos = []
        # --- subconjuntos de `padres` puntos de referencia
        for _ in range(n_sub):
            if _ahora() > fin:
                break
            k = min(padres, len(ref))
            ids = rpy.sample(range(len(ref)), k)
            h = _mutar(recombinar([ref[i] for i in ids], operador, rng), pm, rng)
            nuevos.append(mejorar(rep(h)))
        # --- re-enlazado de caminos en una fraccion de los pares
        pares = [(i, j) for i in range(len(ref)) for j in range(i + 1, len(ref))]
        for (i, j) in rpy.sample(pares, int(round(pct_pr * len(pares)))) if pares else []:
            if _ahora() > fin:
                break
            if rpy.random() < 0.5:
                i, j = j, i
            y = reenlazar(inst, ref[i], ref[j], raz)
            if y is not None:
                n_pr += 1
                nuevos.append(mejorar(y))
        # --- actualizacion del conjunto de referencia
        todos = ref + nuevos
        vtodos = fref + [m.valor(inst, x) for x in nuevos]
        sel = _actualizar_ref(todos, vtodos, n_elite, tam_ref)
        cambio = any(k >= len(ref) for k in sel)
        ref = [todos[k] for k in sel]
        fref = [vtodos[k] for k in sel]
        b = int(np.argmax(fref))
        if fref[b] > fmejor:
            mejor, fmejor, sin_mejora = ref[b].copy(), fref[b], 0
        else:
            sin_mejora += 1
        if not cambio and _ahora() <= fin:           # reconstruccion del conjunto de referencia
            reinicios += 1
            top = sorted(range(len(ref)), key=lambda k: -fref[k])[:n_elite]
            nuevos = diversificar(3 * tam_ref)
            todos = [ref[k] for k in top] + nuevos
            vtodos = [fref[k] for k in top] + [m.valor(inst, x) for x in nuevos]
            sel = _actualizar_ref(todos, vtodos, n_elite, tam_ref)
            ref = [todos[k] for k in sel]
            fref = [vtodos[k] for k in sel]
    return mejor, {"generaciones": gen, "reenlazados": n_pr, "reconstrucciones": reinicios}


# ---------------------------------------------------------------------------
#  3) Optimizacion por colonia de hormigas (MAX-MIN)
# ---------------------------------------------------------------------------
def hormigas(inst, semilla=0, n_hormigas=10, alfa=1.0, beta=20.0, rho=0.1, tau_min=0.02,
             cada_global=5, pasos_bl=10, max_iter=300, max_sin_mejora=50, limite=None):
    """
    Colonia de hormigas MAX-MIN (Clase 12) para la mochila 0/1.
      Componentes: los objetos.  Una solucion es el conjunto de objetos que la hormiga mete.
      Feromona tau_i en [tau_min, 1] por objeto: que tan deseable ha resultado meter el objeto i.
         Comienza en 1 (maximo): al principio las hormigas solo se guian por la heuristica.
      Heuristica eta_i = (p_i / w_i) / max_j (p_j / w_j)  en (0, 1]  (la misma razon del voraz).
      Construccion: cada hormiga escoge el siguiente objeto con probabilidad proporcional a
         tau_i^alfa * eta_i^beta entre los que todavia caben (ruleta sin reposicion).  Eso es
         exactamente una permutacion aleatoria con pesos (Plackett-Luce): se genera con las
         llaves log(u_i) / (tau_i^alfa * eta_i^beta), u_i ~ U(0, 1) (Efraimidis-Spirakis), se
         ordenan los objetos por llave decreciente y se van metiendo los que quepan.  Cuesta
         O(n log n) vectorizado por hormiga, en lugar de n escogencias de O(log n).
      Accion del demonio: la mejor hormiga de la iteracion recibe busqueda local (pasos_bl).
      Evaporacion y deposito:  tau_i <- (1 - rho) * tau_i + rho * [i en la solucion depositada],
         acotado a [tau_min, 1].  Se deposita la mejor de la iteracion y, cada `cada_global`
         iteraciones, la mejor global (intensificacion).
    Para: max_iter iteraciones, max_sin_mejora sin mejorar, cota de Dantzig o tiempo.
    """
    rng = np.random.default_rng(semilla)
    fin = m._fin(limite)
    n = inst.n
    cota = m.cota_dantzig(inst)
    raz = m.razon(inst)
    fin_raz = raz[np.isfinite(raz)]
    rmax = fin_raz.max() if len(fin_raz) and fin_raz.max() > 0 else 1.0
    eta = np.minimum(raz, rmax) / rmax + 1e-12
    eta_b = eta ** beta
    tau = np.ones(n)
    ordw = np.argsort(inst.w, kind="stable")
    w = inst.w
    mejor, fmejor = None, -1
    it = sin_mejora = 0
    while it < max_iter and sin_mejora < max_sin_mejora and fmejor < cota and _ahora() <= fin:
        it += 1
        peso = np.maximum((tau ** alfa) * eta_b, 1e-300)
        mi, fi = None, -1
        for _ in range(n_hormigas):
            llaves = np.log(rng.random(n)) / peso
            x = _llenar(inst, np.argsort(-llaves, kind="stable"), w)
            f = m.valor(inst, x)
            if f > fi:
                mi, fi = x, f
            if _ahora() > fin:
                break
        mi = _bl(inst, mi, ordw, pasos_bl, fin)
        fi = m.valor(inst, mi)
        if fi > fmejor:
            mejor, fmejor, sin_mejora = mi.copy(), fi, 0
        else:
            sin_mejora += 1
        dep = mejor if (cada_global and it % cada_global == 0) else mi
        tau *= (1.0 - rho)
        tau[dep] += rho
        np.clip(tau, tau_min, 1.0, out=tau)
    if mejor is None:                    # ni una iteracion (tiempo agotado): voraz
        mejor = m.voraz(inst)
    return mejor, {"iteraciones": it}
