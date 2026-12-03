"""Smoke test for model hosts behind Hatchet (hatchet_worker.py).

1. A two-step graph, B after A: each step runs `llm-generate` as a child run,
   and B's prompt carries A's reply. Checks B started after A finished.
2. Priority: while a long LOW run holds the only free slot, a LOW and then a
   HIGH run are queued; the HIGH one must start first. Run it with one model
   host connected, or the other host may take the waiting runs.

Runs its own short-lived worker for the graph (it hosts the graph's steps,
not the model calls). Needs the same environment as hatchet_worker.py and a
token of its own:

    HATCHET_CLIENT_TOKEN_FILE=... python tools/hatchet_smoke.py <model>
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import timedelta

from hatchet_sdk import Context, Hatchet
from pydantic import BaseModel

path = os.environ.get("HATCHET_CLIENT_TOKEN_FILE")
if path and not os.environ.get("HATCHET_CLIENT_TOKEN"):
    os.environ["HATCHET_CLIENT_TOKEN"] = open(os.path.expanduser(path)).read().strip()

hatchet = Hatchet()
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SMOKE_MODEL", "")


class GenerateInput(BaseModel):
    model: str
    messages: list[dict]
    think: bool = False
    options: dict = {}
    max_runtime_s: float | None = None


generate = hatchet.stubs.task(name="llm-generate", input_validator=GenerateInput)


class SmokeInput(BaseModel):
    model: str


graph = hatchet.workflow(name="llocket-smoke", input_validator=SmokeInput)


def ask(model: str, prompt: str, n: int = 20) -> dict:
    return generate.run(GenerateInput(model=model, messages=[{"role": "user", "content": prompt}],
                                      options={"num_predict": n, "temperature": 0}))


@graph.task(execution_timeout=timedelta(minutes=20), schedule_timeout=timedelta(minutes=20))
def a(inp: SmokeInput, ctx: Context) -> dict:
    out = ask(inp.model, "Reply with one short word: a colour.")
    return {"text": out["message"]["content"], "worker": out["worker"], "done": time.time()}


@graph.task(parents=[a], execution_timeout=timedelta(minutes=20), schedule_timeout=timedelta(minutes=20))
def b(inp: SmokeInput, ctx: Context) -> dict:
    prev = ctx.task_output(a)
    started = time.time()
    out = ask(inp.model, f"Name one thing that has this colour: {prev['text'].strip()[:40]}")
    return {"text": out["message"]["content"], "worker": out["worker"], "started": started}


def run_graph() -> bool:
    res = graph.run(SmokeInput(model=MODEL))
    ra, rb = res["a"], res["b"]
    ok = rb["started"] >= ra["done"]
    print(f"graph: A on {ra['worker']} ({len(ra['text'])} chars), B on {rb['worker']} "
          f"({len(rb['text'])} chars), B started {rb['started'] - ra['done']:.1f}s after A finished: "
          f"{'ok' if ok else 'FAIL'}")
    return ok


def started_at(run_id: str):
    d = hatchet.runs.get(run_id)
    return min((t.started_at for t in d.tasks if t.started_at), default=None)


def run_priority() -> bool:
    blocker = generate.run(GenerateInput(model=MODEL, messages=[{"role": "user", "content": "Count from 1 to 60."}],
                                        options={"num_predict": 300, "temperature": 0}),
                           wait_for_result=False, priority="LOW")
    time.sleep(5)
    low = generate.run(GenerateInput(model=MODEL, messages=[{"role": "user", "content": "Say ok."}],
                                      options={"num_predict": 5}), wait_for_result=False, priority="LOW")
    time.sleep(1)
    high = generate.run(GenerateInput(model=MODEL, messages=[{"role": "user", "content": "Say ok."}],
                                       options={"num_predict": 5}), wait_for_result=False, priority="HIGH")
    for r in (blocker, low, high):
        r.result()
    s_low, s_high = started_at(low.workflow_run_id), started_at(high.workflow_run_id)
    ok = s_high is not None and s_low is not None and s_high < s_low
    print(f"priority: HIGH (queued second) started {(s_low - s_high).total_seconds():.1f}s before LOW: "
          f"{'ok' if ok else 'FAIL'}")
    return ok


def main() -> int:
    if not MODEL:
        print("usage: hatchet_smoke.py <model>")
        return 2
    if "--worker" in sys.argv:
        hatchet.worker("llocket-smoke", slots=4, workflows=[graph]).start()
        return 0
    child = subprocess.Popen([sys.executable, __file__, MODEL, "--worker"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(8)
        ok = ("--priority-only" in sys.argv or run_graph()) and run_priority()
    finally:
        child.terminate()
        child.wait(timeout=30)
    print("smoke test passed" if ok else "smoke test FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
