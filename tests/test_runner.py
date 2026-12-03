"""runner.py: a claimed job runs on the local Llocket, its result or failure goes back, and a
restarted runner keeps watching the job it had."""
import importlib

import pytest


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setenv("LLOCKET_RUNNER_STATE", str(tmp_path / "state.json"))
    monkeypatch.setenv("LLOCKET_RUNNER_HOST", "host-a")
    monkeypatch.setenv("LLOCKET_RUNNER_HEARTBEAT_S", "0.01")
    import runner as r
    importlib.reload(r)
    return r


class FakeCluster:
    def __init__(self):
        self.calls = []

    def heartbeat(self, job_id, token):
        self.calls.append(("heartbeat", job_id))
        return True

    def result(self, job_id, token, host, output):
        self.calls.append(("result", job_id, host, output["content"]))
        return {"accepted": True}

    def fail(self, job_id, token, error, retry):
        self.calls.append(("fail", job_id, error, retry))
        return {"accepted": True, "status": "queued" if retry else "failed"}


class FakeLocal:
    api = "http://localhost:8000"

    def __init__(self, final):
        self.final, self.submitted, self.purged = final, [], []

    def submit(self, project, messages, **kw):
        self.submitted.append((project, messages, kw))
        return "L1"

    def wait(self, job_id, poll=15.0, **kw):
        import time
        time.sleep(0.05)                     # long enough for a heartbeat
        return self.final

    def purge(self, job_id):
        self.purged.append(job_id)


GOT = {"job": {"id": "J1", "project": "my-project", "model": "m", "purpose": "p", "priority": 2,
               "lane": "standard", "max_runtime_s": None, "tags": ["t"]},
       "input": {"messages": [{"role": "user", "content": "hi"}], "think": True, "sampling_options": {"seed": 1}},
       "token": "tok"}


def test_a_claimed_job_runs_locally_and_its_result_goes_back(runner):
    cluster, local = FakeCluster(), FakeLocal({"status": "done", "output": {"content": "hello"}})
    runner.run_one(cluster, local, GOT)
    project, messages, kw = local.submitted[0]
    assert project == "my-project" and messages[0]["content"] == "hi"
    assert kw["max_attempts"] == 1 and kw["priority"] == 2 and kw["think"] and kw["tags"] == ["t"]
    assert ("result", "J1", "host-a", "hello") in cluster.calls and ("heartbeat", "J1") in cluster.calls
    assert local.purged == ["L1"] and runner.load_state() is None


def test_a_local_failure_goes_back_and_a_runtime_cap_is_not_retried(runner):
    cluster = FakeCluster()
    runner.run_one(cluster, FakeLocal({"status": "failed", "error": "model call failed: boom"}), GOT)
    runner.run_one(cluster, FakeLocal({"status": "failed", "error": "exceeded max runtime: stopped"}), GOT)
    fails = [c for c in cluster.calls if c[0] == "fail"]
    assert [f[3] for f in fails] == [True, False] and fails[0][2].startswith("on host-a: model call failed")


def test_a_restarted_runner_keeps_watching_its_job(runner):
    runner.save_state({"job_id": "J1", "token": "tok", "local_id": "L1"})
    cluster, local = FakeCluster(), FakeLocal({"status": "done", "output": {"content": "later"}})
    runner.watch(cluster, local, runner.load_state())
    assert ("result", "J1", "host-a", "later") in cluster.calls and runner.load_state() is None


def test_an_unreachable_queue_is_tried_again_for_a_finished_result(runner, monkeypatch):
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    tries = []

    def call():
        tries.append(1)
        if len(tries) < 3:
            raise runner.LlocketError("cannot reach the shared queue")
        return {"accepted": True}
    assert runner.until_sent("result", call)["accepted"] and len(tries) == 3
    with pytest.raises(runner.LlocketError):
        runner.until_sent("result", lambda: (_ for _ in ()).throw(runner.LlocketError("HTTP 401", 401)))
