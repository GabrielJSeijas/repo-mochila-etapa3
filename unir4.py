#!/usr/bin/env python3
"""
Une los fragmentos de experimentos4.py y calcula los gaps.

Entrada : <dir>/resultados4_shard*.csv  y  <dir>/mejores4/*.sol  (puede estar en subcarpetas)
          referencias4.csv, datos_e3/resumen3.csv
Salida  : resultados4.csv, resumen4.csv (columnas de resumen3.csv), resumen_todo4.csv
          (entregas 2, 3 y 4 juntas), mejores4.csv y mejores4/

Uso: python unir4.py --entrada descargas_actions --salida resultados4
"""
import argparse
import csv
import glob
import json
import os
import shutil
import statistics as st

AQUI = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default=os.path.join(AQUI, "res4"))
    ap.add_argument("--salida", default=os.path.join(AQUI, "resultados4"))
    ap.add_argument("--referencias", default=os.path.join(AQUI, "referencias4.csv"))
    ap.add_argument("--resumen3", default=os.path.join(AQUI, "datos_e3", "resumen3.csv"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.salida, "mejores4"), exist_ok=True)

    refs = {}
    with open(a.referencias, newline="") as fh:
        for r in csv.DictReader(fh):
            refs[r["instancia"]] = int(float(r["referencia"]))

    filas = []
    for f in sorted(glob.glob(os.path.join(a.entrada, "**", "resultados4_shard*.csv"), recursive=True)):
        with open(f, newline="") as fh:
            filas += list(csv.DictReader(fh))
    if not filas:
        raise SystemExit("no hay resultados4_shard*.csv en %s" % a.entrada)
    orden = {"B": 0, "H": 1, "G": 2}
    filas.sort(key=lambda r: (orden[r["grupo"]], int(r["n"]), r["instancia"], r["algoritmo"]))

    with open(os.path.join(a.salida, "resultados4.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["grupo", "instancia", "n", "c", "algoritmo", "variante", "valores", "tiempos", "extra"])
        wr.writeheader()
        wr.writerows(filas)

    resumen, mejoras_ref = [], []
    for r in filas:
        ref = refs[r["instancia"]]
        v = [float(x) for x in r["valores"].split()]
        t = [float(x) for x in r["tiempos"].split()]
        gaps = [100.0 * (ref - x) / ref for x in v]
        if max(v) > ref:
            mejoras_ref.append((r["instancia"], r["algoritmo"], int(max(v)), ref))
        resumen.append({
            "grupo": r["grupo"], "instancia": r["instancia"], "n": r["n"], "referencia": ref,
            "algoritmo": r["algoritmo"],
            "gap_min": "%.6g" % min(gaps), "gap_medio": "%.6g" % st.mean(gaps), "gap_max": "%.6g" % max(gaps),
            "gap_desv": "%.6g" % (st.pstdev(gaps) if len(gaps) > 1 else 0.0),
            "t_medio": "%.4f" % st.mean(t), "t_max": "%.4f" % max(t), "fuente": "entrega 4"})
    cab = ["grupo", "instancia", "n", "referencia", "algoritmo", "gap_min", "gap_medio", "gap_max", "gap_desv", "t_medio", "t_max", "fuente"]
    with open(os.path.join(a.salida, "resumen4.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cab)
        wr.writeheader()
        wr.writerows(resumen)

    if os.path.exists(a.resumen3):
        with open(a.resumen3, newline="") as fh:
            previo = list(csv.DictReader(fh))
        with open(os.path.join(a.salida, "resumen_todo4.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=cab)
            wr.writeheader()
            wr.writerows(previo)
            wr.writerows(resumen)

    # mejores soluciones
    mej = []
    for f in sorted(glob.glob(os.path.join(a.entrada, "**", "mejores4", "*.sol"), recursive=True)):
        shutil.copy(f, os.path.join(a.salida, "mejores4", os.path.basename(f)))
        with open(f) as fh:
            kv = dict(p.split("=") for p in fh.readline().split())
        mej.append([ "", kv["instancia"], kv["n"], kv["capacidad"], kv["valor"], kv["peso"], kv["algoritmo"], kv["variante"], kv["semilla"]])
    grupo = {r["instancia"]: r["grupo"] for r in resumen}
    for x in mej:
        x[0] = grupo.get(x[1], "")
    with open(os.path.join(a.salida, "mejores4.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["grupo", "instancia", "n", "capacidad", "valor", "peso", "algoritmo", "variante", "semilla"])
        wr.writerows(mej)

    print("filas:", len(filas), "| instancias:", len({r["instancia"] for r in filas}))
    if mejoras_ref:
        print("OJO: mejoraron la referencia en:")
        for x in mejoras_ref:
            print("  ", x)


if __name__ == "__main__":
    main()
