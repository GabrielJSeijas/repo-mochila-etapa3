"""
Experimentos de la tercera entrega.  Escribe resultados3.csv, parametros3.csv y guarda en
mejores/ la mejor solucion encontrada para CADA instancia (mejores/<instancia>.sol).

Algoritmos nuevos (etapa3.py): memetico (MA), dispersa (SS, con re-enlazado de caminos) y
hormigas (ACO).  Para poder compararlos con todo lo anterior en la misma maquina, el modo
principal tambien vuelve a correr voraz, BL (voraz), tabu, recocido, GRASP y genetico de las
entregas 1 y 2.  La PD, OR-Tools, ILS y la BL desde aleatorias (los dos ultimos son los mas
lentos y no son competidores de lo nuevo) se toman de datos_e2/resultados2.csv, que es la
corrida de la segunda entrega con el mismo protocolo (ver tablas_e3.py).

Protocolo (el mismo de la segunda entrega):
  * timeout de 10 minutos por ejecucion (mochila.TIMEOUT); se devuelve lo mejor encontrado;
  * principal: configuracion por defecto, 10 semillas (0..9) por algoritmo aleatorio;
  * parametros: variantes de parametros de los TRES algoritmos nuevos, 5 semillas (0..4), en las
    40 instancias.

Uso:  python3 experimentos3.py [principal|parametros] [procesos] [filtro]
      (filtro = nombres de instancia separados por coma; NINGUNA solo une los resultados)
Los resultados parciales quedan en res3/<modo>/ y se puede volver a correr para retomar.
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import experimentos2 as X
import etapa2 as e2
import etapa3 as e3
import mochila as m

SEMILLAS = list(range(10))
SEMILLAS_PARAM = list(range(5))
RES = "res3"

NUEVOS = {
    "memetico": lambda I, s, **k: e3.memetico(I, semilla=s, **k),
    "dispersa": lambda I, s, **k: e3.dispersa(I, semilla=s, **k),
    "hormigas": lambda I, s, **k: e3.hormigas(I, semilla=s, **k),
}
# algoritmos de las entregas anteriores que se vuelven a correr (aleatorios)
PREVIOS = {k: X.ALEATORIOS[k] for k in ("tabu", "recocido", "grasp", "genetico")}

# variantes de parametros (la primera de cada tecnica es la configuracion por defecto)
VARIANTES = {
    "memetico": [("N=30,k=3,esc", {}), ("k=5", {"padres": 5}), ("k=3,voto", {"operador": "voto"}),
                 ("N=60", {"tam_pob": 60}), ("BL=50", {"pasos_bl": 50})],
    "dispersa": [("b=10,PR=30%", {}), ("PR=0%", {"pct_pr": 0.0}), ("PR=60%", {"pct_pr": 0.6}),
                 ("b=20", {"tam_ref": 20, "n_elite": 10}), ("k=5", {"padres": 5})],
    "hormigas": [("m=10,b=20,r=.1", {}), ("beta=5", {"beta": 5.0}), ("beta=50", {"beta": 50.0}),
                 ("rho=.3", {"rho": 0.3}), ("m=30", {"n_hormigas": 30}), ("BL=50", {"pasos_bl": 50})],
}


class Mejor:
    """Guarda la mejor solucion vista en todas las ejecuciones de una instancia."""

    def __init__(self, I):
        self.I, self.v, self.x, self.quien = I, -1, None, None

    def ver(self, x, alg, variante, semilla):
        assert m.es_factible(self.I, x), (alg, variante, semilla)
        v = m.valor(self.I, x)
        if v > self.v:
            self.v, self.x, self.quien = v, x.copy(), (alg, variante, semilla)

    def escribir(self, carpeta):
        os.makedirs(carpeta, exist_ok=True)
        I = self.I
        alg, var, sem = self.quien
        with open(os.path.join(carpeta, I.nombre + ".sol"), "w") as fh:
            fh.write("instancia=%s n=%d capacidad=%d valor=%d peso=%d algoritmo=%s variante=%s semilla=%d\n" % (
                I.nombre, I.n, I.c, self.v, m.peso(I, self.x), alg, var or "-", sem))
            fh.write(" ".join(str(int(i)) for i in self.x.nonzero()[0]) + "\n")


def _correr(I, fn, semillas, mejor, alg, variante, **kw):
    vals, ts = [], []
    for s in semillas:
        r, t = X.cronometrar(fn, I, s, **kw)
        x = X._x(r)
        mejor.ver(x, alg, variante, s)
        vals.append(m.valor(I, x))
        ts.append(t)
    return vals, ts


def correr_principal(arg):
    grupo, nom = arg
    I = X.cargar(grupo, nom)
    mejor, filas = Mejor(I), []

    def fila(alg, variante, valores, tiempos):
        filas.append(dict(grupo=grupo, instancia=nom, n=I.n, c=I.c, algoritmo=alg, variante=variante,
                          valores=" ".join("%d" % v for v in valores),
                          tiempos=" ".join("%.6f" % t for t in tiempos), extra=""))

    for alg, fn in (("voraz", lambda: m.voraz(I)), ("bl_voraz", lambda: m.busqueda_local(I, m.voraz(I))[0])):
        x, t = X.cronometrar(fn)
        if t < 5:
            t = min([t] + [X.cronometrar(fn)[1] for _ in range(2)])
        mejor.ver(x, alg, "", 0)
        fila(alg, "", [m.valor(I, x)], [t])
    for alg, fn in list(PREVIOS.items()) + list(NUEVOS.items()):
        vals, ts = _correr(I, fn, SEMILLAS, mejor, alg, "defecto")
        fila(alg, "defecto", vals, ts)
        print("  ", nom, alg, "listo", flush=True)
    guardar(filas, "principal", nom)
    mejor.escribir(os.path.join(RES, "principal", "mejores"))
    print("listo", nom, flush=True)


def correr_parametros(arg):
    grupo, nom = arg
    I = X.cargar(grupo, nom)
    mejor, filas = Mejor(I), []
    for alg, vs in VARIANTES.items():
        for etq, kw in vs[1:]:                 # la primera es la de defecto (ya esta en principal)
            vals, ts = _correr(I, NUEVOS[alg], SEMILLAS_PARAM, mejor, alg, etq, **kw)
            filas.append(dict(grupo=grupo, instancia=nom, n=I.n, c=I.c, algoritmo=alg, variante=etq,
                              valores=" ".join("%d" % v for v in vals),
                              tiempos=" ".join("%.6f" % t for t in ts), extra=""))
            print("  ", nom, alg, etq, "listo", flush=True)
    guardar(filas, "parametros", nom)
    mejor.escribir(os.path.join(RES, "parametros", "mejores"))
    print("listo (parametros)", nom, flush=True)


def guardar(filas, modo, nom):
    os.makedirs(os.path.join(RES, modo), exist_ok=True)
    with open(os.path.join(RES, modo, nom + ".csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        wr.writeheader()
        wr.writerows(filas)


def leer_sol(ruta):
    with open(ruta) as fh:
        enc = dict(kv.split("=", 1) for kv in fh.readline().split())
        idx = [int(t) for t in fh.readline().split()]
    return enc, idx


def unir_mejores():
    """
    Une las mejores soluciones de los distintos modos/maquinas: para cada instancia se queda con la
    de mayor valor, RECALCULANDO valor y peso a partir de la lista de objetos (no se confia en el
    encabezado).  Escribe mejores/<instancia>.sol y mejores.csv.
    """
    os.makedirs("mejores", exist_ok=True)
    filas = []
    for g, nom in X.lista_instancias():
        cands = [os.path.join(RES, modo, "mejores", nom + ".sol") for modo in ("principal", "parametros")]
        cands = [c for c in cands if os.path.exists(c)]
        if not cands:
            continue
        I = X.cargar(g, nom)
        mejor = None
        for c in cands:
            enc, idx = leer_sol(c)
            v, w = int(I.p[idx].sum()), int(I.w[idx].sum())
            assert w <= I.c and len(set(idx)) == len(idx), (nom, c)
            if mejor is None or v > mejor[0]:
                mejor = (v, w, enc, idx)
        v, w, enc, idx = mejor
        with open(os.path.join("mejores", nom + ".sol"), "w") as fh:
            fh.write("instancia=%s n=%d capacidad=%d valor=%d peso=%d algoritmo=%s variante=%s semilla=%s\n" % (
                nom, I.n, I.c, v, w, enc["algoritmo"], enc["variante"], enc["semilla"]))
            fh.write(" ".join(map(str, idx)) + "\n")
        filas.append(dict(grupo=g, instancia=nom, n=I.n, capacidad=I.c, valor=v, peso=w,
                          algoritmo=enc["algoritmo"], variante=enc["variante"], semilla=enc["semilla"]))
    if filas:
        with open("mejores.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
            wr.writeheader()
            wr.writerows(filas)


def main():
    modo = sys.argv[1] if len(sys.argv) > 1 else "principal"
    trabajos = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    insts = X.lista_instancias()
    if len(sys.argv) > 3:
        insts = [g for g in insts if any(s in g[1] for s in sys.argv[3].split(","))]
    insts.sort(key=lambda g: -X.cargar(*g).n)
    fn = correr_principal if modo == "principal" else correr_parametros
    pend = [g for g in insts if not os.path.exists(os.path.join(RES, modo, g[1] + ".csv"))]
    with Pool(trabajos) as pool:
        for _ in pool.imap_unordered(fn, pend):
            pass
    salida = "resultados3.csv" if modo == "principal" else "parametros3.csv"
    filas = []
    for g in X.lista_instancias():
        ruta = os.path.join(RES, modo, g[1] + ".csv")
        if os.path.exists(ruta):
            filas += list(csv.DictReader(open(ruta)))
    if filas:
        with open(salida, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
            wr.writeheader()
            wr.writerows(filas)
    unir_mejores()


if __name__ == "__main__":
    main()
