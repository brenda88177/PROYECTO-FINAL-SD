<<<<<<< HEAD
# Servidor distribuido de pipelines de entrenamiento

Coordinador + nodos por gRPC en Docker. Entrena regresión lineal, MLP y CNN
sobre nuScenes mini y guarda cada resultado en `resultados.db` (lo que lee `graficas.py`).

## Por qué tus métricas no se acercaban a R² = 1
Los `objetos.csv` y `recortes.npy` anteriores eran **ruido aleatorio**: `lidar_points`
era uniforme entre 5 y 495 sin relación con ninguna variable (correlaciones < 0.15), y los
recortes eran ruido de píxeles. Con eso ningún modelo puede aprender. Hay que generar los
datos **desde nuScenes** (paso 1). Además se corrigió:
- partición **por escena** (train 1-6, val 7-8, test 9-10), como pide el PDF;
- la **categoría** entra como variable (one-hot);
- variables físicas `1/d²` y `ancho·alto/d²` (los puntos lidar caen con el cuadrado de la distancia);
- MLP con variables y objetivo **normalizados**, minilotes y épocas configurables;
- CNN con etiquetas **reales** (vehículo / peatón / otros), no `randint`;
- semillas fijas → mismas métricas al repetir un trabajo.

## Levantar desde cero
```bash
# 1) Datos (una vez, en tu máquina; nuScenes mini lo da el profesor)
pip install nuscenes-devkit pillow pandas numpy
python prepare_data.py --dataroot /ruta/nuscenes --version v1.0-mini
#    (solo para probar el sistema sin nuScenes: python prepare_data.py --sintetico)

# 2) Sistema (N = 1, 2 o 4 nodos)
mkdir -p modelos
docker compose up -d --build --scale nodo=2 coordinador nodo

# 3) Cliente interactivo
docker compose run --rm cliente

# 4) Gráficas en vivo (en tu máquina)
python graficas.py
```

## Medir la reducción de tiempo
```bash
docker compose run --rm nodo python3 baseline.py          # T_base: 34 trabajos en serie, 1 nodo
# cliente -> opción 4: imprime "Tiempo total" = T_distribuido
docker compose run --rm cliente python3 baseline.py --comparar   # métricas vs referencia
```
`reducción % = (T_base − T_dist) / T_base · 100`. Repite con `--scale nodo=1,2,4` y varias veces.
Ajusta `epocas` de la CNN en `referencia.py` para que cada trabajo dure ≥ 1 min.

## Arquitectura
```
 cliente ──gRPC──► COORDINADOR ◄──gRPC── nodo 1..N
                   (cola + estado en     (heartbeat, pide trabajo,
                    resultados.db)        ejecuta lineal/mlp/cnn)
                                          └─► modelos/<job_id>/  (checkpoint, modelo, métricas)
```

## Patrones
| Patrón | Dónde | Razón |
|---|---|---|
| Coordinador con cola | `cola.py` | genera el grid, mantiene estados pendiente/corriendo/terminado/fallido |
| Health check + heartbeat | `nodo.py`, `Cola.revisar` | 3 latidos perdidos → nodo caído, sus trabajos vuelven a la cola; nodo no listo no recibe trabajo |
| Timeout | `Cola.revisar`, `timeout=` en llamadas | plazo por modelo (60 / 300 / 900 s); al vencer se reasigna |
| Retry con backoff + jitter | `reintento.py`, `Cola.reportar` | llamadas gRPC pasajeras y trabajos fallidos (máx. 3 intentos); seguro por idempotencia |
| Idempotencia | `calcular_job_id`, `reportar` | job_id = hash(modelo, config, versión de datos, semilla); un resultado por job_id (`UNIQUE`); escritura atómica (`os.replace`) |
| Bulkhead (recomendado) | `nodo.py` | límite por modelo y nodo (varias lineales, una CNN) + límites de CPU/memoria del contenedor |
| Consumidores competidores (recomendado) | `PedirTrabajo` | los nodos piden trabajo al quedar libres; los rápidos toman más |
| Circuit breaker (recomendado) | `Cola._fallo_nodo` | 3 fallos seguidos → no se le envía nada 30 s |

## Tolerancia a fallos
- **Nodo cae**: `docker stop <nodo>` → sin heartbeat → trabajos reasignados; el checkpoint en `modelos/<job_id>/` evita empezar de cero (MLP cada 10 épocas, CNN cada época).
- **Nodo lento**: `RETRASO_S=120` en un nodo; vence el plazo y se reasigna. Si el lento termina después, su resultado se descarta.
- **Envío repetido**: mismo trabajo ⇒ mismo job_id ⇒ "ya existía", sin duplicar.
- **Coordinador cae**: todo el estado está en `resultados.db`; con `restart: unless-stopped` vuelve, devuelve a la cola lo que estaba corriendo y los nodos retoman con sus latidos.

## Pendiente / límites
- El código gRPC (coordinador, nodo, cliente) y la CNN en PyTorch **no se ejecutaron en el entorno donde se preparó esto** (sin grpc ni torch); sí se probaron `cola.py`, los pipelines lineal/MLP, el checkpoint, el determinismo y `graficas.py`. Corre una prueba completa con `--sintetico` antes de usar nuScenes.
- `prepare_data.py` (extracción de nuScenes) no se pudo probar sin el dataset; revisa que el conteo de filas y escenas (1-10) sea el esperado.
- Con `--sintetico` el R² alto **no demuestra nada** sobre nuScenes.
- No incluye el dashboard web (punto extra) ni la base como servicio web.
=======
# PROYECTO-FINAL-SD
>>>>>>> 52d73385d47f0587c6d6fa64a26cc15d19c48a9d
