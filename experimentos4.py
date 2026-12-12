#!/usr/bin/env python3
"""
Etapa 4 -- Metaheuristica propia (Caimanera) y metaheuristica del otro equipo (NSP).

Corre las dos metaheuristicas sobre las 40 instancias de siempre (grupos B, H y G),
con varias semillas, y guarda:

  <salida>/resultados4_shardK.csv   mismo esquema que resultados3.csv
                                    (grupo,instancia,n,c,algoritmo,variante,valores,tiempos,extra)
  <salida>/mejores4/<inst>__<alg>.sol   mejor solucion de cada par (instancia, algoritmo)

Uso local (todo):          python experimentos4.py
Un subconjunto:            python experimentos4.py --instancias knapPI_1_100_1000_1 gen_1_10000_100000
Fragmento k de N (Actions): python experimentos4.py --shard 3 --nshards 20
Prueba rapida:             python experimentos4.py --semillas 2 --tmax 5 --instancias knapPI_1_100_1000_1
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import mochila_e4 as m
from caimanera import Mochila as MochilaCaimanera, caimanera
from nsp_mochila import nsp

AQUI = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- carga
def _leer_tokens(ruta, nombre):
    """Formato 'n c' + n filas 'p w' (tolera una columna extra de indice o saltos de linea raros)."""
    with open(ruta, encoding="utf-8") as fh:
        tok = fh.read().split()
    n, c = int(float(tok[0])), int(float(tok[1]))
    resto = tok[2:]
    if len(resto) == 2 * n:
        cols = 2
    elif len(resto) == 3 * n:
        cols = 3
    else:
        raise ValueError("%s: formato inesperado (%d tokens para n=%d)" % (ruta, len(resto), n))
    p = [int(float(resto[cols * i + cols - 2])) for i in range(n)]
    w = [int(float(resto[cols * i + cols - 1])) for i in range(n)]
    return m.Instancia(nombre, p, w, c, None)


def _optimo(ruta):
    try:
        with open(ruta, encoding="utf-8") as fh:
            return int(float(fh.read().split()[0]))
    except (OSError, ValueError, IndexError):
        return None


def cargar(base):
    """Devuelve [(grupo, Instancia)] con las 40 instancias del benchmark (B, H, G)."""
    res = []
    # B: large_scale (tipos 1 y 2 de Pisinger, n = 100..10000)
    for f in sorted(glob.glob(os.path.join(base, "large_scale", "knapPI_*"))):
        nom = os.path.basename(f)
        I = _leer_tokens(f, nom)
        I.optimo = _optimo(os.path.join(base, "large_scale-optimum", nom))
        res.append(("B", I))
    # H: pisinger_hard, tipos 11..16 con n = 10000, las dos primeras instancias de cada archivo
    for t in range(11, 17):
        ruta = os.path.join(base, "pisinger_hard", "knapPI_%d_10000_1000.csv" % t)
        if not os.path.exists(ruta):
            continue
        for k, I in enumerate(m.leer_pisinger(ruta, cuantas=2), 1):
            I.nombre = "knapPI_%d_10000_1000_%d" % (t, k)
            res.append(("H", I))
    # G: generadas
    for f in sorted(glob.glob(os.path.join(base, "generadas", "gen_*"))):
        nom = os.path.basename(f)
        if nom.endswith(".sol"):
            continue
        res.append(("G", _leer_tokens(f, nom)))
    return res


def cargar_referencias(ruta):
    ref = {}
    if os.path.exists(ruta):
        with open(ruta, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["referencia"]:
                    ref[r["instancia"]] = int(float(r["referencia"]))
    return ref


# ------------------------------------------------------------------------- reparto
def repartir(instancias, nshards):
    """LPT: el costo estimado crece con n; devuelve una lista de listas de indices."""
    orden = sorted(range(len(instancias)), key=lambda i: -len(instancias[i][1].p))
    carga = [0.0] * nshards
    grupos = [[] for _ in range(nshards)]
    for i in orden:
        n = len(instancias[i][1].p)
        costo = n ** 1.15
        k = min(range(nshards), key=lambda j: carga[j])
        grupos[k].append(i)
        carga[k] += costo
    return grupos


# ----------------------------------------------------------------------- algoritmos
def correr_caimanera(I, semilla, tmax):
    t = time.perf_counter()
    P = MochilaCaimanera(I, semilla=semilla)
    x, info = caimanera(P, semilla=semilla, tiempo_max=tmax)
    dt = time.perf_counter() - t
    extra = {k: info[k] for k in ("minutos", "goles") if k in info}
    return x, dt, extra


def correr_nsp(I, semilla, tmax):
    t = time.perf_counter()
    x, info = nsp(I, semilla, tiempo_max=tmax)
    dt = time.perf_counter() - t
    extra = {k: info[k] for k in ("ciclos", "mejoras", "muertes", "parasitos") if k in info}
    return x, dt, extra


ALGORITMOS = [("caimanera", correr_caimanera), ("nsp", correr_nsp)]


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(AQUI, "inst"))
    ap.add_argument("--referencias", default=os.path.join(AQUI, "referencias4.csv"))
    ap.add_argument("--salida", default=os.path.join(AQUI, "res4"))
    ap.add_argument("--semillas", type=int, default=10)
    ap.add_argument("--tmax", type=float, default=90.0, help="segundos maximos por corrida")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--instancias", nargs="*", default=None)
    ap.add_argument("--algoritmos", nargs="*", default=None, help="caimanera nsp")
    args = ap.parse_args()

    datos = cargar(args.base)
    if args.instancias:
        datos = [d for d in datos if d[1].nombre in set(args.instancias)]
    if not datos:
        sys.exit("No se encontraron instancias en %s" % args.base)
    refs = cargar_referencias(args.referencias)
    mios = repartir(datos, args.nshards)[args.shard]
    datos = [datos[i] for i in sorted(mios)]
    algs = [a for a in ALGORITMOS if not args.algoritmos or a[0] in args.algoritmos]

    os.makedirs(os.path.join(args.salida, "mejores4"), exist_ok=True)
    ruta_csv = os.path.join(args.salida, "resultados4_shard%d.csv" % args.shard)
    print("shard %d/%d: %d instancias, %d semillas, tmax=%.0fs" % (
        args.shard, args.nshards, len(datos), args.semillas, args.tmax), flush=True)

    with open(ruta_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["grupo", "instancia", "n", "c", "algoritmo", "variante", "valores", "tiempos", "extra"])
        for grupo, I in datos:
            n = len(I.p)
            ref = refs.get(I.nombre)
            if I.optimo is not None and ref is not None and I.optimo != ref:
                print("  aviso: %s optimo del archivo %s != referencia %s" % (I.nombre, I.optimo, ref), flush=True)
            for nombre_alg, fn in algs:
                valores, tiempos, extras = [], [], []
                mejor = (-1, None, None)
                for s in range(args.semillas):
                    x, dt, extra = fn(I, s, args.tmax)
                    if not m.es_factible(I, x):
                        raise RuntimeError("solucion infactible: %s %s semilla %d" % (nombre_alg, I.nombre, s))
                    v = int(m.valor(I, x))
                    valores.append(v)
                    tiempos.append(dt)
                    extras.append(extra)
                    if v > mejor[0]:
                        mejor = (v, s, [i + 1 for i in range(n) if x[i]])
                    print("  %-10s %-26s s=%d valor=%d t=%.2fs %s" % (nombre_alg, I.nombre, s, v, dt, extra), flush=True)
                wr.writerow([grupo, I.nombre, n, I.c, nombre_alg, "", " ".join(map(str, valores)),
                             " ".join("%.6f" % t for t in tiempos), json.dumps(extras, separators=(",", ":"))])
                fh.flush()
                v, s, idx = mejor
                peso = sum(I.w[i - 1] for i in idx)
                with open(os.path.join(args.salida, "mejores4", "%s__%s.sol" % (I.nombre, nombre_alg)), "w") as sf:
                    sf.write("instancia=%s n=%d capacidad=%d valor=%d peso=%d algoritmo=%s variante=defecto semilla=%d\n"
                             % (I.nombre, n, I.c, v, peso, nombre_alg, s))
                    sf.write(" ".join(map(str, idx)) + "\n")
    print("listo:", ruta_csv, flush=True)


if __name__ == "__main__":
    main()
