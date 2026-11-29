"""Coordinador gRPC: recibe peticiones, mantiene la cola y reparte trabajos."""
import json
import os
import threading
import time
from concurrent import futures

import grpc

import analisis_pb2
import analisis_pb2_grpc
from cola import MODELOS, Cola
from pipelines.comun import es_sintetico, version_datos

DB = os.getenv("DB_PATH", "resultados.db")
MAX_JOBS_POR_PETICION = 500


class Servicio(analisis_pb2_grpc.CoordinadorServicer):

    def __init__(self, cola):
        self.cola = cola

    def EnviarPeticion(self, req, ctx):
        if req.modelo not in MODELOS:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT,
                      f"Modelo no soportado: '{req.modelo}'. Usa: {', '.join(MODELOS)}")
        try:
            base = json.loads(req.config_json or "{}")
            grid = json.loads(req.grid_json or "{}")
            assert isinstance(base, dict) and isinstance(grid, dict)
            assert all(isinstance(v, list) and v for v in grid.values())
        except Exception:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT,
                      "config_json debe ser un objeto y grid_json un objeto de listas")

        configs = Cola.expandir(base, grid)
        if len(configs) > MAX_JOBS_POR_PETICION:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "grid demasiado grande")

        envios = []
        for c in configs:
            jid, nuevo, estado = self.cola.enviar(req.modelo, c)
            envios.append(analisis_pb2.InfoEnvio(job_id=jid, nuevo=nuevo, estado=estado))
        print(f"[peticion] {req.modelo}: {len(envios)} trabajos "
              f"({sum(e.nuevo for e in envios)} nuevos)", flush=True)
        return analisis_pb2.RespuestaPeticion(envios=envios)

    def ConsultarEstado(self, req, ctx):
        trabajos = [analisis_pb2.InfoTrabajo(
            job_id=j["job_id"], modelo=j["modelo"], estado=j["estado"],
            nodo=j["nodo"] or "", intentos=j["intentos"],
            reasignaciones=j["reasignaciones"], config_json=j["config"] or "",
            resultado_json=j["resultado"] or "", error=j["error"] or "",
            tiempo_s=j["tiempo_s"] or 0.0) for j in self.cola.estado(list(req.job_ids))]
        nodos = [analisis_pb2.InfoNodo(
            nodo_id=n["nodo_id"], estado=n["estado"], listo=n["listo"],
            segundos_sin_latido=n["segundos_sin_latido"], fallos=n["fallos"],
            circuito_abierto=n["circuito_abierto"]) for n in self.cola.nodos()]
        return analisis_pb2.ListaTrabajos(trabajos=trabajos, nodos=nodos)

    def Heartbeat(self, req, ctx):
        self.cola.heartbeat(req.nodo_id, req.listo)
        return analisis_pb2.Ack(aceptado=True)

    def PedirTrabajo(self, req, ctx):
        t = self.cola.pedir(req.nodo_id, list(req.modelos_libres))
        if t is None:
            return analisis_pb2.Trabajo()
        print(f"[asigna] {t['job_id']} ({t['modelo']}) -> {req.nodo_id}", flush=True)
        return analisis_pb2.Trabajo(job_id=t["job_id"], modelo=t["modelo"],
                                    config_json=t["config"], plazo_s=t["plazo_s"])

    def ReportarResultado(self, req, ctx):
        metricas = json.loads(req.metricas_json) if req.metricas_json else None
        r = self.cola.reportar(req.job_id, req.nodo_id, req.ok, metricas,
                               req.error, req.tiempo_s)
        print(f"[resultado] {req.job_id} de {req.nodo_id}: {r}", flush=True)
        return analisis_pb2.Ack(aceptado=(r == "aceptado"), detalle=r)


def monitor(cola):
    while True:
        time.sleep(2)
        try:
            for e in cola.revisar():
                print("[monitor]", e, flush=True)
        except Exception as ex:                       # el monitor no debe morir
            print("[monitor] error:", ex, flush=True)


def main():
    cola = Cola(DB,
                timeouts={"lineal": int(os.getenv("TIMEOUT_LINEAL", "60")),
                          "mlp": int(os.getenv("TIMEOUT_MLP", "300")),
                          "cnn": int(os.getenv("TIMEOUT_CNN", "900"))})
    threading.Thread(target=monitor, args=(cola,), daemon=True).start()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    analisis_pb2_grpc.add_CoordinadorServicer_to_server(Servicio(cola), server)
    server.add_insecure_port("[::]:50051")
    server.start()

    print("=" * 40)
    print("Coordinador listo en :50051")
    print("Version de datos:", version_datos())
    if es_sintetico():
        print("AVISO: los datos son SINTETICOS (solo para pruebas)")
    print("=" * 40, flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
