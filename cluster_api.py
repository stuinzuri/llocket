#!/usr/bin/env python3
"""Llocket's API plus the remote-runner routes (cluster.py): run this instead
of api:app on a queue that hosts elsewhere take jobs from.

    POST /runner/claim               {host}  -> the next job for host, leased ({job, input, token}), or 204
    POST /runner/jobs/{id}/start     {host}  -> lease this queued job to host (409 with why if it can't)
    POST /runner/jobs/{id}/heartbeat {token} -> {held: bool}; false: the lease is lost (finishing still counts if first)
    POST /runner/jobs/{id}/result    {token, host, output} -> {accepted}; the first result is kept
    POST /runner/jobs/{id}/fail      {token, error, retry}  -> {accepted, status}
    GET  /healthz                    -> queue writable (else 503), and each runner's last contact
    GET  /metrics                    api.py's, plus llocket_runner_events_total and _last_seen_seconds per host

Everything clients use (POST /jobs, GET /jobs/{id}, ...) is api.py's,
unchanged. The runner routes need `Authorization: Bearer <LLOCKET_RUNNER_TOKEN>`;
with no token set they are refused. One process only (cluster.py's lock):

    LLOCKET_RUNNER_TOKEN=... python3 -m uvicorn cluster_api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import hmac
import os
import threading
from typing import Optional

from fastapi import Header, HTTPException, Response
from pydantic import BaseModel

import cluster
import metrics
import placement
import api
from api import app

api.JOB_LOCK = cluster._lock          # purge never lands between a finish's write and its move

metrics.EXTRA.append(cluster.runner_metrics)
# Which jobs a host takes: earliest estimated finish across the live hosts (placement.py).
# LLOCKET_PLACEMENT=fifo gives every host the plain queue order instead.
PICK = None if os.environ.get("LLOCKET_PLACEMENT") == "fifo" else placement.pick_for(cluster.LAST_SEEN, cluster.LAST_MODEL)

RUNNER_TOKEN = os.environ.get("LLOCKET_RUNNER_TOKEN", "")
REAP_EVERY_S = float(os.environ.get("LLOCKET_REAP_EVERY_S", "10"))


def _auth(authorization: Optional[str]) -> None:
    scheme, _, given = (authorization or "").partition(" ")
    given = given.strip() if scheme == "Bearer" else ""
    if not RUNNER_TOKEN or not hmac.compare_digest(given, RUNNER_TOKEN):
        raise HTTPException(status_code=401, detail="runner token missing or wrong")


class Host(BaseModel):
    host: str


class Beat(BaseModel):
    token: str


class Result(BaseModel):
    token: str
    host: str
    output: dict


class Failure(BaseModel):
    token: str
    error: str
    retry: bool = True


@app.get("/healthz")
def healthz():
    """For a monitor: 200 while the queue can be written, 503 when it can't."""
    h = cluster.health()
    if not h["ok"]:
        from fastapi.responses import JSONResponse
        return JSONResponse(h, status_code=503)
    return h


@app.post("/runner/claim")
def runner_claim(req: Host, authorization: Optional[str] = Header(None)):
    _auth(authorization)
    got = cluster.claim(req.host, pick=PICK)
    if got is None:
        return Response(status_code=204)
    print(f"[{got['job']['id']}] leased to {req.host}", flush=True)
    return got


@app.post("/runner/jobs/{job_id}/start")
def runner_start(job_id: str, req: Host, authorization: Optional[str] = Header(None)):
    _auth(authorization)
    try:
        got = cluster.start(job_id, req.host)
    except cluster.LeaseError as e:
        raise HTTPException(status_code=409, detail=str(e))
    print(f"[{job_id}] leased to {req.host}", flush=True)
    return got


@app.post("/runner/jobs/{job_id}/heartbeat")
def runner_heartbeat(job_id: str, req: Beat, authorization: Optional[str] = Header(None)):
    _auth(authorization)
    return {"held": cluster.heartbeat(job_id, req.token)}


@app.post("/runner/jobs/{job_id}/result")
def runner_result(job_id: str, req: Result, authorization: Optional[str] = Header(None)):
    _auth(authorization)
    try:
        out = cluster.finish(job_id, req.token, req.host, req.output)
    except cluster.LeaseError as e:
        raise HTTPException(status_code=409, detail=str(e))
    print(f"[{job_id}] result from {req.host}: {'kept' if out['accepted'] else 'dropped, ' + out['why']}",
          flush=True)
    return out


@app.post("/runner/jobs/{job_id}/fail")
def runner_fail(job_id: str, req: Failure, authorization: Optional[str] = Header(None)):
    _auth(authorization)
    out = cluster.fail(job_id, req.token, req.error, req.retry)
    print(f"[{job_id}] failure reported: {'-> ' + out['status'] if out['accepted'] else 'ignored, ' + out['why']}",
          flush=True)
    return out


def _reaper() -> None:
    """Expired leases back to the queue; finished jobs past retention pruned
    (there is no local worker here to do it)."""
    import time
    from lib import prune_finished
    last_prune = 0.0
    while True:
        time.sleep(REAP_EVERY_S)
        try:
            for job_id in cluster.reap_expired():
                print(f"[{job_id}] lease expired, put back", flush=True)
            if time.monotonic() - last_prune > 3600:
                last_prune = time.monotonic()
                gone = prune_finished()
                if gone:
                    print(f"pruned {len(gone)} finished job(s) past retention", flush=True)
        except Exception as e:  # noqa: BLE001 -- keep reaping
            print(f"reaper: {e}", flush=True)


@app.on_event("startup")
def _start_reaper():
    threading.Thread(target=_reaper, daemon=True).start()
