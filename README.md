# Proyecto Mochila 0/1 — CI5652 Diseño de Algoritmos II (Etapas 1 a 3)

Ángel Valero (18-10436), Alejandra Mármol (20-10408), Gabriel Seijas (19-00036).

## Archivos

| Archivo | Qué tiene |
|---|---|
| `mochila.py` | Lectura de instancias y algoritmos de la Etapa 1 (PD, voraz, BL, ILS) |
| `etapa2.py` | BL desde aleatorias, búsqueda tabú, recocido simulado, GRASP, genético |
| `etapa3.py` | **Etapa 3:** memético (recombinación de k ≥ 3 padres + búsqueda local), búsqueda dispersa (distancia de Hamming + re-enlazado de caminos) y colonia de hormigas (MAX-MIN) |
| `experimentos3.py` | Corre todo lo de la etapa 3, escribe `resultados3.csv` / `parametros3.csv` y guarda la **mejor solución de cada instancia** en `mejores/` |
| `tablas_e3.py` | Arma las tablas LaTeX de la etapa 3 (`tablas3/`), `cifras3.json` y `resumen3.csv` |
| `datos_e2/` | Resultados de la etapa 2 (`resultados2.csv`, `parametros2.csv`): ILS, BL desde aleatorias, PD y OR-Tools no se repiten en la etapa 3 |
| `generar.py` | Genera las 16 instancias del grupo G (ya están en `inst/generadas`) |
| `experimentos2.py` | Corre todo y escribe `resultados2.csv` / `parametros2.csv` |
| `tablas_e2.py` | Arma las tablas LaTeX del informe (`tablas/`) a partir de los CSV |
| `inst/` | Instancias: B (Ortega), H (Pisinger, solo las 2 primeras de cada archivo), G (generadas, de 10 000 a 100 000 objetos) |

## Correr en la nube con GitHub Actions (gratis)

1. Crear un repo **privado** en GitHub y subir esta carpeta tal cual (incluida `.github/`).
2. En el repo: pestaña **Actions** → workflow **experimentos** → **Run workflow**.
3. Se lanza una máquina por instancia (40 para la corrida principal y 6 para el estudio de parámetros, hasta 20 a la vez). Al final, el job `tablas` une todo.
4. Cuando termine (aprox. 3 a 4 h, por las 4 instancias de 100 000 objetos), entrar a la corrida y bajar el artifact **resultados** (zip con `resultados2.csv`, `parametros2.csv`, `tablas/` y `res/`).

Máquinas: `ubuntu-latest` de GitHub, cada instancia en su propia máquina y en un solo proceso.

## Correr en una máquina propia

```bash
pip install -r requirements.txt
python3 experimentos2.py principal 2      # 2 procesos en paralelo
python3 experimentos2.py parametros 2 knapPI_1_10000_1000_1,knapPI_2_2000_1000_1,knapPI_14_10000_1000_1,knapPI_16_10000_1000_1,gen_3_10000_100000,gen_5_10000_100000
python3 tablas_e2.py
```

Si se interrumpe, se vuelve a correr el mismo comando y retoma: cada instancia terminada queda guardada en `res/<modo>/`.


## Etapa 3 (memético, búsqueda dispersa, hormigas)

GitHub Actions → workflow **experimentos3** → **Run workflow**. Lanza 40 máquinas para la corrida principal
(10 semillas por algoritmo; incluye de nuevo voraz, BL, tabú, recocido, GRASP y genético para comparar en la
misma máquina) y 40 para el estudio de parámetros (variantes de los 3 algoritmos nuevos, 5 semillas), hasta
20 a la vez. El job final `tablas` une todo; hay que bajar el artifact **resultados3**:

| Archivo | Qué tiene |
|---|---|
| `resultados3.csv`, `parametros3.csv` | Valores y tiempos de cada ejecución |
| `mejores/<instancia>.sol` y `mejores.csv` | Mejor solución encontrada para cada instancia (encabezado con valor, peso y quién la encontró; segunda línea con los índices, base 0, de los objetos en la mochila). Al unir se recalculan valor y peso y se comprueba la factibilidad |
| `tablas3/`, `cifras3.json`, `resumen3.csv` | Tablas LaTeX, cifras sueltas para el texto y un CSV plano (mejor/medio/peor gap, desviación y tiempo por instancia y algoritmo) |

En una máquina propia:

```bash
pip install -r requirements.txt
python3 experimentos3.py principal 2 knapPI_1_100_1000_1,knapPI_2_500_1000_1   # 2 procesos, 2 instancias
python3 experimentos3.py parametros 2 knapPI_1_100_1000_1,knapPI_2_500_1000_1
python3 tablas_e3.py
```
