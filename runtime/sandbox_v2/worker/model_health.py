"""Readiness is established only by the supervised, authenticated startup probes."""


def ready(worker, capability):
    supervisor = worker.supervisor
    return bool(supervisor and supervisor.ready(capability))
