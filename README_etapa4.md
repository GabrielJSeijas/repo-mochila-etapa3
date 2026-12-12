# Etapa 4 -- Caimanera vs. NSP (CI5652)

Archivos nuevos para el repositorio de la Etapa 3 (no tocan nada de lo anterior):

| archivo | que es |
|---|---|
| `mochila_e4.py` | lectura de instancias y utilidades (version sin numpy obligatorio); no pisa el `mochila.py` del repo |
| `caimanera.py` | nuestra metaheuristica (la version que ya tenemos, importando de `mochila_e4`) |
| `nsp_mochila.py` | Neural Shell Projection del otro equipo, adaptada a la mochila 0/1 |
| `experimentos4.py` | corre las dos sobre las 40 instancias (B, H, G), 10 semillas |
| `unir4.py` | une los fragmentos y calcula gaps contra la misma referencia de siempre |
| `referencias4.csv` | referencia (optimo / mejor conocido) de cada instancia, tomada de `resumen3.csv` |
| `datos_e3/resumen3.csv` | resultados de las entregas 2 y 3, para compararlos con los nuevos |
| `.github/workflows/experimentos4.yml` | workflow de Actions (20 fragmentos en paralelo + union) |

La carpeta `inst/` es la que ya esta en el repo; el `mochila.py` viejo no se toca.

## Correr en GitHub Actions

1. Copiar estos archivos a la raiz del repo (junto a `mochila.py` e `inst/`) y hacer push.
   Si el push rechaza el workflow (el token no tiene permiso `workflow`), crear
   `.github/workflows/experimentos4.yml` desde la web de GitHub (Add file -> Create new file).
2. Pestana **Actions** -> **Experimentos Etapa 4 (Caimanera y NSP)** -> **Run workflow**
   (semillas = 10, tmax = 90 segundos por corrida).
3. Cuando terminen todos los trabajos, bajar el artefacto **resultados4** (zip) de la ultima
   ejecucion y pasarlo. Trae: `resultados4.csv`, `resumen4.csv`, `resumen_todo4.csv`,
   `mejores4.csv` y la carpeta `mejores4/` con las mejores soluciones.

Si un fragmento falla, el trabajo `unir` igual corre con los demas; avisar cual fallo.

## Prueba local rapida (opcional)

    python experimentos4.py --instancias knapPI_1_100_1000_1 --semillas 2 --tmax 5 --salida res4_prueba

## Que hace cada corrida

* **Caimanera**: `caimanera(Mochila(inst, semilla=s), semilla=s, tiempo_max=tmax)` con los parametros por defecto
  (por_lado=7, minutos=20000, paciencia=3000).
* **NSP**: `nsp(inst, s, tiempo_max=tmax)` con los parametros por defecto de `nsp_mochila.py`
  (5 shells, 15 movimientos por turno, tabu 13, exploracion 0.33, parasito tras 25 ciclos sin mejora).
* Las dos verifican factibilidad de cada solucion; si alguna sale infactible el fragmento se detiene.
