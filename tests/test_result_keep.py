import json
import os
import stat
import time

import result_keep

REQ = {"model": "some-model", "messages": [{"role": "user", "content": "a placeholder prompt"}],
       "think": True, "options": {"temperature": 0.7}, "max_runtime_s": None, "project": "my-project"}
RESULT = {"message": {"role": "assistant", "content": "a placeholder reply"}, "done_reason": "stop"}


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t


def make(tmp_path, **kw):
    clock = kw.pop("clock", None) or Clock()
    logs = []
    k = result_keep.Keep(directory=str(tmp_path / "keep"), clock=clock, log=logs.append,
                         **{"keep_s": 3600, "max_count": 200, **kw})
    return k, clock, logs


def test_a_retry_of_the_same_run_with_the_same_input_hits(tmp_path):
    k, _, _ = make(tmp_path)
    assert k.get("run-1", REQ) is None
    assert k.put("run-1", REQ, RESULT)
    assert k.get("run-1", dict(REQ)) == RESULT


def test_a_different_input_misses(tmp_path):
    k, _, _ = make(tmp_path)
    k.put("run-1", REQ, RESULT)
    for change in ({"model": "other-model"}, {"think": False}, {"options": {"temperature": 0.8}},
                   {"messages": [{"role": "user", "content": "another prompt"}]}):
        assert k.get("run-1", {**REQ, **change}) is None


def test_a_new_run_with_the_same_input_misses(tmp_path):
    k, _, _ = make(tmp_path)
    k.put("run-1", REQ, RESULT)
    assert k.get("run-2", REQ) is None
    assert k.get("", REQ) is None


def test_the_hash_ignores_key_order():
    assert result_keep.request_hash({"a": 1, "b": {"c": 2, "d": 3}}) == \
        result_keep.request_hash({"b": {"d": 3, "c": 2}, "a": 1})


def test_a_result_expires(tmp_path):
    k, clock, _ = make(tmp_path)
    k.put("run-1", REQ, RESULT)
    clock.t += 3599
    assert k.get("run-1", REQ) == RESULT
    clock.t += 2
    assert k.get("run-1", REQ) is None


def test_prune_drops_expired_and_keeps_the_newest_within_the_cap(tmp_path):
    k, clock, _ = make(tmp_path, max_count=3)
    d = tmp_path / "keep"
    for i in range(5):
        assert k.put(f"run-{i}", REQ, RESULT)
        assert k.get(f"run-{i}", REQ) == RESULT  # the one just written survives its own prune
        clock.t += 1
    assert len(os.listdir(d)) == 3
    assert k.get("run-0", REQ) is None and k.get("run-1", REQ) is None
    assert k.get("run-4", REQ) == RESULT
    clock.t += 3600
    assert k.prune() == 3 and os.listdir(d) == []


def test_a_corrupt_or_unreadable_file_is_a_miss(tmp_path):
    k, _, _ = make(tmp_path)
    k.put("run-1", REQ, RESULT)
    p = tmp_path / "keep" / (result_keep.key("run-1", REQ) + ".json")
    p.write_text("{not json")
    assert k.get("run-1", REQ) is None
    p.write_text(json.dumps(["a list"]))
    assert k.get("run-1", REQ) is None
    p.write_text(json.dumps({"run_id": "run-1", "kept_at": "soon", "result": {}}))
    assert k.get("run-1", REQ) is None


def test_off_when_keep_s_is_zero(tmp_path, monkeypatch):
    k, _, _ = make(tmp_path)
    k.put("run-1", REQ, RESULT)
    monkeypatch.setenv("LLOCKET_KEEP_DIR", str(tmp_path / "keep"))
    monkeypatch.setenv("LLOCKET_KEEP_S", "0")
    off = result_keep.Keep()
    assert not off.enabled
    assert off.get("run-1", REQ) is None
    assert not off.put("run-2", REQ, RESULT)
    off.prune()
    assert os.listdir(tmp_path / "keep") == []


def test_settings_come_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("LLOCKET_KEEP_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.delenv("LLOCKET_KEEP_S", raising=False)
    monkeypatch.delenv("LLOCKET_KEEP_MAX", raising=False)
    k = result_keep.Keep()
    assert k.dir == str(tmp_path / "elsewhere") and k.keep_s == 24 * 3600 and k.max_count == 200


def test_files_are_private(tmp_path):
    k, _, _ = make(tmp_path)
    k.put("run-1", REQ, RESULT)
    d = tmp_path / "keep"
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    (f,) = os.listdir(d)
    assert f.endswith(".json") and stat.S_IMODE(os.stat(d / f).st_mode) == 0o600


def test_a_failed_write_is_logged_and_never_raises(tmp_path):
    blocker = tmp_path / "keep"
    blocker.write_text("a file where the directory should be")
    k, _, logs = make(tmp_path)
    assert k.put("run-1", REQ, RESULT) is False
    assert len(logs) == 1 and "run-1" in logs[0] and "placeholder" not in logs[0]
    assert k.get("run-1", REQ) is None
