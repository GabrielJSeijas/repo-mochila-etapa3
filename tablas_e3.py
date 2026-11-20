"""
Genera las tablas LaTeX de la tercera entrega (carpeta tablas3/) y cifras3.json.

Entradas:  resultados3.csv, parametros3.csv, mejores.csv  (experimentos3.py)
           datos_e2/resultados2.csv, datos_e2/parametros2.csv  (corrida de la segunda entrega)

La comparacion incluye TODAS las entregas.  Para cada instancia:
  * Entrega 1 y 2:  voraz, BL (voraz), tabu, recocido, GRASP y genetico se volvieron a correr en
    esta entrega (resultados3.csv, misma maquina y mismo protocolo que los algoritmos nuevos);
    ILS y BL desde aleatorias se toman de la corrida de la entrega 2 (resultados2.csv), igual
    que la PD y OR-Tools, que no se repitieron.
  * Entrega 3: memetico, dispersa y hormigas.
Referencia: la de la entrega 2 (optimo publicado en B y H; en G el optimo de OR-Tools o el mejor
valor conocido), subida al mayor valor que haya aparecido en cualquier corrida (entregas 2 y 3).
gap = 100 * (ref - f(x)) / ref.
"""
import csv
import json
import os
import statistics as st

import experimentos2 as X

os.makedirs("tablas3", exist_ok=True)


def leer(ruta):
    filas = list(csv.DictReader(open(ruta))) if os.path.exists(ruta) else []
    for r in filas:
        r["vals"] = [int(v) for v in r["valores"].split()] if r["valores"] else []
        r["ts"] = [float(t) for t in r["tiempos"].split()] if r["tiempos"] else []
    return filas


R2, P2 = leer("datos_e2/resultados2.csv"), leer("datos_e2/parametros2.csv")
R3, P3 = leer("resultados3.csv"), leer("parametros3.csv")
MEJ = {r["instancia"]: r for r in csv.DictReader(open("mejores.csv"))} if os.path.exists("mejores.csv") else {}

INST = X.lista_instancias()
GRUPOS = ("B", "H", "G")
ALGS = ["voraz", "bl_voraz", "bl_aleat", "ils", "tabu", "recocido", "grasp", "genetico",
        "memetico", "dispersa", "hormigas"]
NUEVOS = ["memetico", "dispersa", "hormigas"]
PREV = ALGS[:8]
ETQ = {"pd": "PD", "voraz": "Voraz", "bl_voraz": "BL (voraz)", "bl_aleat": "BL (aleat.)", "ils": "ILS",
       "tabu": "Tabú", "recocido": "Recocido", "grasp": "GRASP", "genetico": "Genético",
       "memetico": "Memético", "dispersa": "Dispersa", "hormigas": "Hormigas"}
CORTA = {"voraz": "Vor.", "bl_voraz": "BL", "bl_aleat": "BLa", "ils": "ILS", "tabu": "Tabú", "recocido": "RS",
         "grasp": "GR", "genetico": "AG", "memetico": "MA", "dispersa": "BD", "hormigas": "ACO"}
DE_E2 = ("bl_aleat", "ils")                 # no se repitieron: se toman de la entrega 2

por2 = {(r["instancia"], r["algoritmo"]): r for r in R2}
por3 = {(r["instancia"], r["algoritmo"]): r for r in R3}


def fila_de(nm, a):
    return por2[(nm, a)] if a in DE_E2 else por3[(nm, a)]


hechas = [(g, nm) for g, nm in INST if (nm, "memetico") in por3]
GRUPOS = tuple(g for g in GRUPOS if any(gg == g for gg, _ in hechas))     # (en la corrida completa, los tres)

# ---------------- referencias
ref, ref_info, ref2 = {}, {}, {}
for g, nm in hechas:
    if g in ("B", "H"):
        ref2[nm] = int(X.cargar(g, nm).optimo)
        ref_info[nm] = "publicado"
    else:
        o = por2[(nm, "ortools")]
        mej2 = max(v for r in R2 + P2 if r["instancia"] == nm and r["algoritmo"] != "cota_dantzig" for v in r["vals"])
        if o["variante"] == "optimo":
            ref2[nm], ref_info[nm] = o["vals"][0], "OR-Tools (óptimo)"
        else:
            vo = o["vals"][0] if o["vals"] else -1
            ref2[nm] = max(mej2, vo)
            ref_info[nm] = "mejor conocido"
    vistos = [v for r in R3 + P3 if r["instancia"] == nm for v in r["vals"]]
    ref[nm] = max([ref2[nm]] + vistos)
    if g in ("B", "H") or ref_info[nm].startswith("OR-Tools"):
        assert ref[nm] == ref2[nm], ("un valor supera al optimo!", nm, ref[nm], ref2[nm])
    elif ref[nm] > ref2[nm]:
        ref_info[nm] = "mejor conocido (entrega 3)"
    if nm in MEJ:
        assert int(MEJ[nm]["valor"]) <= ref[nm]


def gaps(nm, r):
    return [100.0 * (ref[nm] - v) / ref[nm] for v in r["vals"]]


def media(nm, a):
    return st.mean(gaps(nm, fila_de(nm, a)))


def fg(v):
    if v < 5e-7:
        return "0"
    if v >= 1:
        return "%.2f" % v
    if v >= 0.01:
        return "%.3f" % v
    if v >= 0.0001:
        return "%.4f" % v
    return "%.1e" % v


def ft(t):
    if t < 1e-3:
        return "%.2f\\,ms" % (1000 * t)
    if t < 1:
        return "%.0f\\,ms" % (1000 * t) if t >= 0.1 else "%.1f\\,ms" % (1000 * t)
    if t < 100:
        return "%.1f\\,s" % t
    return "%.0f\\,s" % t


def esc(s):
    return s.replace("_", "\\_")


def entero(v):
    return "{:,}".format(int(v)).replace(",", "\\,")


S, out = {}, {}

# ---------------- gap promedio por instancia
for g in GRUPOS:
    filas = []
    for gg, nm in hechas:
        if gg != g:
            continue
        medias = [media(nm, a) for a in ALGS]
        mejor = min(medias)
        cel = [("\\textbf{%s}" % fg(v)) if abs(v - mejor) < 1e-12 else fg(v) for v in medias]
        filas.append("\\texttt{%s} & %s & %s \\\\ \\hline" % (esc(nm), por3[(nm, "memetico")]["n"], " & ".join(cel)))
    out["inst_" + g] = "\n".join(filas)

# ---------------- estadisticas por instancia de los algoritmos nuevos: mejor / media / peor gap
for g in GRUPOS:
    filas = []
    for gg, nm in hechas:
        if gg != g:
            continue
        cel = []
        for a in NUEVOS:
            gs = gaps(nm, por3[(nm, a)])
            cel += [fg(min(gs)), fg(st.mean(gs)), fg(max(gs))]
        filas.append("\\texttt{%s} & %s \\\\ \\hline" % (esc(nm), " & ".join(cel)))
    out["estad_" + g] = "\n".join(filas)

# ---------------- tiempo promedio por instancia
for g in GRUPOS:
    filas = []
    for gg, nm in hechas:
        if gg != g:
            continue
        filas.append("\\texttt{%s} & %s \\\\ \\hline" % (
            esc(nm), " & ".join(ft(st.mean(fila_de(nm, a)["ts"])) for a in ALGS)))
    out["tiempo_" + g] = "\n".join(filas)


# ---------------- resumen global por grupo
def resumen_alg(a, inst):
    medias = [media(nm, a) for nm in inst]
    mejores = [min(gaps(nm, fila_de(nm, a))) for nm in inst]
    peores = [max(gaps(nm, fila_de(nm, a))) for nm in inst]
    alcanz = sum(1 for nm in inst if min(gaps(nm, fila_de(nm, a))) < 1e-9)
    corr = sum(sum(1 for x in gaps(nm, fila_de(nm, a)) if x < 1e-9) for nm in inst)
    return alcanz, st.mean(medias), st.mean(mejores), st.mean(peores), corr


filas = []
for a in ALGS:
    cel = []
    for g in GRUPOS:
        inst = [nm for gg, nm in hechas if gg == g]
        k, med, mej, peo, corr = resumen_alg(a, inst)
        S.setdefault(a, {})[g] = dict(alcanz=k, gap=med, mejor=mej, peor=peo, corridas=corr, n=len(inst))
        cel += ["%d" % k, fg(med)]
    filas.append("%s & %s \\\\ \\hline" % (ETQ[a], " & ".join(cel)))
out["resumen"] = "\n".join(filas)

filas = []
for a in ALGS:
    if a in ("voraz", "bl_voraz"):
        continue
    cel = []
    for g in GRUPOS:
        d = S[a][g]
        cel += [fg(d["mejor"]), fg(d["gap"]), fg(d["peor"]), "%d" % d["corridas"]]
    filas.append("%s & %s \\\\ \\hline" % (ETQ[a], " & ".join(cel)))
out["variab"] = "\n".join(filas)

# ---------------- tiempos medios por grupo
filas = []
for a in ALGS:
    cel = []
    for g in GRUPOS:
        inst = [nm for gg, nm in hechas if gg == g]
        ts = [st.mean(fila_de(nm, a)["ts"]) for nm in inst]
        tmax = max(max(fila_de(nm, a)["ts"]) for nm in inst)
        S[a][g].update(t=st.mean(ts), tmax=tmax)
        cel.append("%s {\\scriptsize(máx. %s)}" % (ft(st.mean(ts)), ft(tmax)))
    filas.append("%s & %s \\\\ \\hline" % (ETQ[a], " & ".join(cel)))
out["tiempos"] = "\n".join(filas)

# ---------------- ranking promedio (1 = mejor gap medio en la instancia; empates comparten rango)
def rangos(vals):
    orden = sorted(range(len(vals)), key=lambda k: vals[k])
    r = [0.0] * len(vals)
    i = 0
    while i < len(orden):
        j = i
        while j + 1 < len(orden) and abs(vals[orden[j + 1]] - vals[orden[i]]) < 1e-9:
            j += 1
        for k in range(i, j + 1):
            r[orden[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


rk = {a: {g: [] for g in GRUPOS} for a in ALGS}
for g, nm in hechas:
    for a, r in zip(ALGS, rangos([media(nm, a) for a in ALGS])):
        rk[a][g].append(r)
filas = []
for a in ALGS:
    cel = [("%.2f" % st.mean(rk[a][g])) for g in GRUPOS] + ["%.2f" % st.mean(sum((rk[a][g] for g in GRUPOS), []))]
    S[a]["rango"] = dict(zip(GRUPOS + ("todas",), [float(c) for c in cel]))
    filas.append("%s & %s \\\\ \\hline" % (ETQ[a], " & ".join(cel)))
out["rangos"] = "\n".join(filas)

# ---------------- duelo: cada algoritmo nuevo contra el mejor de las entregas 1 y 2 en cada instancia
filas = []
for a in NUEVOS:
    cel = []
    for g in GRUPOS:
        gan = emp = per = 0
        for gg, nm in hechas:
            if gg != g:
                continue
            mp = min(media(nm, b) for b in PREV)
            d = media(nm, a) - mp
            if abs(d) < 1e-9:
                emp += 1
            elif d < 0:
                gan += 1
            else:
                per += 1
        S[a][g]["duelo"] = (gan, emp, per)
        cel.append("%d / %d / %d" % (gan, emp, per))
    filas.append("%s & %s \\\\ \\hline" % (ETQ[a], " & ".join(cel)))
out["duelo"] = "\n".join(filas)

# ---------------- mejores soluciones guardadas
for g in GRUPOS:
    filas = []
    for gg, nm in hechas:
        if gg != g:
            continue
        if nm in MEJ:
            mj = MEJ[nm]
            gp = 100.0 * (ref[nm] - int(mj["valor"])) / ref[nm]
            filas.append("\\texttt{%s} & %s & %s & %s & %s \\\\ \\hline" % (
                esc(nm), entero(ref[nm]), entero(mj["valor"]), fg(gp),
                ETQ.get(mj["algoritmo"], mj["algoritmo"])))
    out["mejores_" + g] = "\n".join(filas)
S["mejores_en_ref"] = sum(1 for nm in MEJ if nm in ref and int(MEJ[nm]["valor"]) == ref[nm])
S["n_instancias"] = len(hechas)

# ---------------- referencia del grupo G
filas = []
for gg, nm in hechas:
    if gg != "G":
        continue
    o = por2[(nm, "ortools")]
    filas.append("\\texttt{%s} & %s & %s & %s & %s & %s \\\\ \\hline" % (
        esc(nm), por2[(nm, "voraz")]["n"], entero(ref2[nm]), entero(ref[nm]),
        {"optimo": "sí", "no_demostrado": "no"}.get(o["variante"], "no (mem.)"),
        "sí" if ref[nm] > ref2[nm] else "no"))
out["refG"] = "\n".join(filas)
S["G_ref_mejorada"] = [nm for gg, nm in hechas if gg == "G" and ref[nm] > ref2[nm]]

# ---------------- estudio de parametros (40 instancias, 5 semillas)
import experimentos3 as E3

if P3:
    pinst = [nm for g, nm in hechas if any(r["instancia"] == nm for r in P3)]
    S["param_inst"] = len(pinst)
    filas = []
    for a, vs in E3.VARIANTES.items():
        for k, (etq, _) in enumerate(vs):
            cel_g = {g: [] for g in GRUPOS}
            peor, hits, tms, total = [], 0, [], 0
            for g, nm in hechas:
                if nm not in pinst:
                    continue
                if k == 0:                       # defecto: las primeras 5 semillas de la corrida principal
                    r = dict(por3[(nm, a)])
                    r["vals"], r["ts"] = r["vals"][:5], r["ts"][:5]
                else:
                    r = next(x for x in P3 if x["instancia"] == nm and x["algoritmo"] == a and x["variante"] == etq)
                gs = gaps(nm, r)
                cel_g[g].append(st.mean(gs))
                peor.append(max(gs))
                hits += sum(1 for x in gs if x < 1e-9)
                total += len(gs)
                tms.append(st.mean(r["ts"]))
            todas = sum(cel_g.values(), [])
            S.setdefault("param", {}).setdefault(a, {})[etq] = dict(
                gap=st.mean(todas), gaps={g: st.mean(v) for g, v in cel_g.items()}, peor=st.mean(peor),
                hits=hits, total=total, t=st.mean(tms))
            d = S["param"][a][etq]
            filas.append("%s & %s%s & %s & %s & %s & %s & %s & %d/%d & %s \\\\ %s" % (
                ETQ[a] if k == 0 else "", etq, " (defecto)" if k == 0 else "", fg(d["gaps"].get("B", float("nan"))),
                fg(d["gaps"].get("H", float("nan"))), fg(d["gaps"].get("G", float("nan"))), fg(d["gap"]), fg(d["peor"]), hits, total, ft(d["t"]),
                "\\hline" if k == len(vs) - 1 else "\\cline{2-9}"))
    out["param"] = "\n".join(filas)
    # mejor variante de cada algoritmo (menor gap medio sobre todas las instancias; empate: menor tiempo)
    filas, S["mejor_variante"] = [], {}
    for a in E3.VARIANTES:
        etq, d = min(S["param"][a].items(), key=lambda kv: (round(kv[1]["gap"], 9), kv[1]["t"]))
        S["mejor_variante"][a] = etq
        filas.append("%s & %s & %s & %s & %s & %s & %d/%d \\\\ \\hline" % (
            ETQ[a], etq, fg(d["gaps"].get("B", float("nan"))), fg(d["gaps"].get("H", float("nan"))),
            fg(d["gaps"].get("G", float("nan"))), fg(d["gap"]), d["hits"], d["total"]))
    out["afinada"] = "\n".join(filas)

for k, v in out.items():
    open(os.path.join("tablas3", k + ".tex"), "w").write(v + "\n")
json.dump(S, open("cifras3.json", "w"), indent=1, ensure_ascii=False, default=str)

# CSV plano con todo (una fila por instancia y algoritmo)
with open("resumen3.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["grupo", "instancia", "n", "referencia", "algoritmo", "gap_min", "gap_medio", "gap_max",
                 "gap_desv", "t_medio", "t_max", "fuente"])
    for g, nm in hechas:
        for a in ALGS:
            r = fila_de(nm, a)
            gs = gaps(nm, r)
            wr.writerow([g, nm, r["n"], ref[nm], a, "%.6g" % min(gs), "%.6g" % st.mean(gs), "%.6g" % max(gs),
                         "%.6g" % (st.pstdev(gs) if len(gs) > 1 else 0), "%.4f" % st.mean(r["ts"]),
                         "%.4f" % max(r["ts"]), "entrega 2" if a in DE_E2 else "entrega 3"])
print(json.dumps({a: S[a] for a in ALGS}, indent=1, ensure_ascii=False, default=str)[:3000])
