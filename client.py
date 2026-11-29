"""Cliente: envia peticiones, consulta el estado y muestra el mejor resultado."""
import json
import os
import time

import grpc

import analisis_pb2
import analisis_pb2_grpc
from referencia import REFERENCIA
from reintento import con_reintentos

COORDINADOR = os.getenv("COORDINADOR", "coordinador:50051")
NOMBRES = {"lineal": "Regresion lineal", "mlp": "MLP", "cnn": "CNN"}
# metrica de seleccion (en VALIDACION) por modelo
CRITERIO = {"lineal": "val_r2", "mlp": "val_r2", "cnn": "val_accuracy"}


class Cliente:
    def __init__(self):
        self.stub = analisis_pb2_grpc.CoordinadorStub(grpc.insecure_channel(COORDINADOR))

    # ---------------------------------------------------------------- rpc
    def enviar(self, modelo, base, grid):
        try:
            r = con_reintentos(lambda: self.stub.EnviarPeticion(
                analisis_pb2.Peticion(modelo=modelo, config_json=json.dumps(base),
                                      grid_json=json.dumps(grid)), timeout=10))
        except grpc.RpcError as e:
            print(f"\nRechazado: {e.code().name} - {e.details()}")
            return []
        nuevos = sum(x.nuevo for x in r.envios)
        print(f"\n{len(r.envios)} trabajos de {NOMBRES[modelo]} "
              f"({nuevos} nuevos, {len(r.envios) - nuevos} ya existian)")
        return [x.job_id for x in r.envios]

    def estado(self, ids=()):
        return con_reintentos(lambda: self.stub.ConsultarEstado(
            analisis_pb2.ConsultaEstado(job_ids=list(ids)), timeout=10))

    # ----------------------------------------------------------- vistas
    def esperar(self, ids):
        t0 = time.time()
        print("Esperando resultados (Ctrl+C para volver al menu)...")
        try:
            while True:
                r = self.estado(ids)
                c = {}
                for t in r.trabajos:
                    c[t.estado] = c.get(t.estado, 0) + 1
                vivos = sum(n.estado == "vivo" for n in r.nodos)
                print(f"\r  pendientes={c.get('pendiente', 0)} "
                      f"corriendo={c.get('corriendo', 0)} "
                      f"terminados={c.get('terminado', 0)} "
                      f"fallidos={c.get('fallido', 0)} | nodos vivos={vivos}   ",
                      end="", flush=True)
                if c.get("pendiente", 0) + c.get("corriendo", 0) == 0:
                    print(f"\n\nTiempo total: {time.time() - t0:.1f} s")
                    return
                time.sleep(2)
        except KeyboardInterrupt:
            print()

    def tabla(self, ids=()):
        r = self.estado(ids)
        print(f"\n{'job_id':<18}{'modelo':<8}{'estado':<11}{'nodo':<14}{'int':<5}{'reasig':<7}")
        for t in r.trabajos:
            print(f"{t.job_id:<18}{t.modelo:<8}{t.estado:<11}{t.nodo[:12]:<14}"
                  f"{t.intentos:<5}{t.reasignaciones:<7}")
        print("\nNodos:")
        for n in r.nodos:
            extra = " (circuito abierto)" if n.circuito_abierto else ""
            print(f"  {n.nodo_id[:14]:<16}{n.estado:<7}listo={n.listo} "
                  f"ultimo latido hace {n.segundos_sin_latido:.0f}s{extra}")

    def mejor(self, ids=()):
        r = self.estado(ids)
        for modelo in ("lineal", "mlp", "cnn"):
            ok = [t for t in r.trabajos if t.modelo == modelo and t.estado == "terminado"]
            if not ok:
                continue
            crit = CRITERIO[modelo]

            def clave(t):
                m = json.loads(t.resultado_json)
                v = m.get(crit)
                return v if v is not None else float("-inf")

            b = max(ok, key=clave)
            m = json.loads(b.resultado_json)
            print(f"\n=== Mejor {NOMBRES[modelo]} ({len(ok)} terminados; "
                  f"elegido por {crit}) ===")
            print("config :", b.config_json)
            if modelo == "cnn":
                print(f"test   : accuracy={m['accuracy']:.4f}  (val={m['val_accuracy']:.4f})")
                print("matriz de confusion (filas=real, cols=pred):", m["matriz_confusion"])
            else:
                print(f"test   : RMSE={m['rmse']:.2f}  R2={m['r2']:.4f}")
                print(f"val    : RMSE={m['val_rmse']:.2f}  R2={m['val_r2']:.4f}")
            print(f"nodo={b.nodo}  tiempo={b.tiempo_s:.1f}s  job_id={b.job_id}")


def menu():
    print("\n" + "=" * 40)
    print("   SISTEMA DISTRIBUIDO DE ENTRENAMIENTO")
    print("=" * 40)
    print("1. Regresion lineal (grid de referencia, 8 trabajos)")
    print("2. MLP              (grid de referencia, 18 trabajos)")
    print("3. CNN              (grid de referencia, 8 trabajos)")
    print("4. Conjunto de referencia completo (34 trabajos)")
    print("5. Estado de trabajos y nodos")
    print("6. Mejor resultado por modelo")
    print("7. Peticion personalizada (JSON)")
    print("0. Salir")
    return input("Opcion: ").strip()


def main():
    c = Cliente()
    mios = []
    while True:
        op = menu()
        try:
            if op == "0":
                break
            elif op in ("1", "2", "3"):
                m = {"1": "lineal", "2": "mlp", "3": "cnn"}[op]
                ids = c.enviar(m, *REFERENCIA[m])
                mios += ids
                if ids:
                    c.esperar(ids)
                    c.mejor(ids)
            elif op == "4":
                ids = []
                for m, (base, grid) in REFERENCIA.items():
                    ids += c.enviar(m, base, grid)
                mios += ids
                if ids:
                    c.esperar(ids)
                    c.mejor(ids)
            elif op == "5":
                c.tabla(mios)
            elif op == "6":
                c.mejor(mios)
            elif op == "7":
                m = input("Modelo (lineal/mlp/cnn): ").strip()
                base = json.loads(input('Config fija (JSON, ej. {"alpha": 1}): ') or "{}")
                grid = json.loads(input('Grid (JSON, ej. {"alpha": [0.1, 1]}) o vacio: ') or "{}")
                ids = c.enviar(m, base, grid)
                mios += ids
                if ids:
                    c.esperar(ids)
                    c.mejor(ids)
            else:
                print("Opcion invalida.")
        except json.JSONDecodeError:
            print("JSON invalido.")
        except grpc.RpcError as e:
            print(f"\nError de comunicacion: {e.code().name}")


if __name__ == "__main__":
    main()
