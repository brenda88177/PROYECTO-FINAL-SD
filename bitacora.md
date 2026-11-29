# Bitacora de experimentos

Todos los trabajos se envian por el sistema distribuido (opcion 7 del cliente).

## Conjunto de referencia
| Modelo | Trabajos | Mejor config (por val) | Test | Tiempo | Nodo |
|---|---|---|---|---|---|
| Lineal | 8 | | RMSE= R2= | | |
| MLP | 18 | | RMSE= R2= | | |
| CNN | 8 | | Acc= | | |

## Experimento E1
| Campo | |
|---|---|
| ID / job_id | |
| Hipotesis | Ej.: sin las variables 1/d² y area/d² (`"ingenieria": false`) el R² baja mucho |
| Modelo y datos | lineal, nuScenes v1.0-mini, particion por escena 1-6/7-8/9-10 |
| Configuracion | `{"tipo":"ridge","alpha":1,"ingenieria":false,"seed":42}` |
| Resultados | val: ... test: ... tiempo: ... nodo: ... |
| Conclusion | |

## Experimento E2  (copiar la tabla)
## Experimento E3  (copiar la tabla)
