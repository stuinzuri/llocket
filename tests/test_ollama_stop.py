"""call_ollama's should_stop: a stopped call closes its connection at once,
also before the first byte, and a call without it behaves as before."""

from __future__ import annotations

import importlib
import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

CHUNKS = [
    {"message": {"role": "assistant", "content": "", "thinking": "hm"}, "done": False},
    {"message": {"role": "assistant", "content": "Hello"}, "done": False},
    {"message": {"role": "assistant", "content": " world"}, "done": False},
    {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
     "prompt_eval_count": 12, "eval_count": 3, "total_duration": 5000, "load_duration": 100,
     "prompt_eval_duration": 2000, "eval_duration": 1500},
]
EXPECTED = {
    "message": {"content": "Hello world", "thinking": "hm"},
    "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 3, "total_duration": 5000,
    "load_duration": 100, "prompt_eval_duration": 2000, "eval_duration": 1500,
}


class FakeOllama:
    """/api/chat streaming NDJSON in chunked encoding, like Ollama. Modes:
    "normal" (whole stream), "slow" (a chunk every 0.3 s, endless),
    "stall" (two chunks, then silence), "silent" (nothing at all)."""

    def __init__(self, mode: str):
        self.mode = mode
        self.closed = threading.Event()     # the client ended the connection
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                if fake.mode == "silent":
                    fake._wait_for_close(self.connection)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    if fake.mode == "normal":
                        for c in CHUNKS:
                            self._chunk(c)
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    elif fake.mode == "stall":
                        self._chunk(CHUNKS[0])
                        self._chunk(CHUNKS[1])
                        fake._wait_for_close(self.connection)
                    else:  # slow, until the client goes away
                        while True:
                            self._chunk(CHUNKS[1])
                            time.sleep(0.3)
                except OSError:
                    fake.closed.set()

            def _chunk(self, obj):
                data = (json.dumps(obj) + "\n").encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.host = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _wait_for_close(self, conn):
        conn.settimeout(10)
        try:
            if conn.recv(1) == b"":
                self.closed.set()
        except OSError:
            self.closed.set()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def lib():
    import lib as _lib
    return importlib.reload(_lib)


@pytest.fixture
def fake():
    made = []

    def make(mode):
        f = FakeOllama(mode)
        made.append(f)
        return f
    yield make
    for f in made:
        f.stop()


def _after(seconds):
    t = time.monotonic() + seconds
    return lambda: time.monotonic() >= t


def test_normal_stream_same_result_with_or_without_should_stop(lib, fake):
    f = fake("normal")
    assert lib.call_ollama(f.host, "m", [{"role": "user", "content": "hi"}]) == EXPECTED
    assert lib.call_ollama(f.host, "m", [{"role": "user", "content": "hi"}], should_stop=lambda: False) == EXPECTED


def test_stop_mid_stream_closes_the_connection(lib, fake):
    import llama_server
    f = fake("slow")
    t0 = time.monotonic()
    with pytest.raises(llama_server.Stopped):
        lib.call_ollama(f.host, "m", [], should_stop=_after(1.0))
    assert time.monotonic() - t0 < 3.0
    assert f.closed.wait(3)


def test_stop_while_the_stream_is_stalled(lib, fake):
    import llama_server
    f = fake("stall")
    t0 = time.monotonic()
    with pytest.raises(llama_server.Stopped):
        lib.call_ollama(f.host, "m", [], should_stop=_after(1.0))
    assert time.monotonic() - t0 < 3.0
    assert f.closed.wait(3)


def test_stop_before_the_first_byte(lib, fake):
    import llama_server
    f = fake("silent")
    t0 = time.monotonic()
    with pytest.raises(llama_server.Stopped):
        lib.call_ollama(f.host, "m", [], should_stop=_after(1.0))
    assert time.monotonic() - t0 < 3.0
    assert f.closed.wait(3)
    assert not [t for t in threading.enumerate() if t.name == "llocket-stop-watch"]


def test_no_should_stop_keeps_max_runtime(lib, fake):
    f = fake("slow")
    with pytest.raises(lib.RuntimeLimitExceeded):
        lib.call_ollama(f.host, "m", [], max_runtime=1)
    with pytest.raises(lib.RuntimeLimitExceeded):          # unchanged with should_stop given too
        lib.call_ollama(f.host, "m", [], max_runtime=1, should_stop=lambda: False)
    f2 = fake("silent")
    with pytest.raises(lib.RuntimeLimitExceeded):          # cap hit before the first byte
        lib.call_ollama(f2.host, "m", [], max_runtime=1, should_stop=lambda: False)


def test_no_should_stop_never_starts_a_watch(lib, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no watch without should_stop")
    monkeypatch.setattr(lib, "StopWatch", boom)

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __iter__(self):
            for c in CHUNKS:
                yield (json.dumps(c) + "\n").encode()

    monkeypatch.setattr(lib.urllib.request, "urlopen", lambda req, timeout: Stream())
    assert lib.call_ollama("http://h", "m", []) == EXPECTED


def test_llama_server_call_stops_before_the_first_byte(lib, fake):
    import llama_server
    f = fake("silent")
    port = int(f.host.rsplit(":", 1)[1])
    t0 = time.monotonic()
    with pytest.raises(llama_server.Stopped):
        llama_server.call(port, {"messages": []}, should_stop=_after(1.0))
    assert time.monotonic() - t0 < 3.0
    assert f.closed.wait(3)


def _fake_hatchet(monkeypatch):
    sdk = types.ModuleType("hatchet_sdk")

    class Hatchet:
        def task(self, **kw):
            return lambda fn: fn

    sdk.Hatchet, sdk.Context = Hatchet, object
    labels = types.ModuleType("hatchet_sdk.types.labels")
    labels.WorkerLabel = dict
    monkeypatch.setitem(sys.modules, "hatchet_sdk", sdk)
    monkeypatch.setitem(sys.modules, "hatchet_sdk.types", types.ModuleType("hatchet_sdk.types"))
    monkeypatch.setitem(sys.modules, "hatchet_sdk.types.labels", labels)


def test_run_model_passes_should_stop_to_ollama(monkeypatch, tmp_path):
    pytest.importorskip("pydantic")
    _fake_hatchet(monkeypatch)
    monkeypatch.setenv("LLOCKET_BACKENDS_FILE", str(tmp_path / "none.json"))
    monkeypatch.setenv("LLOCKET_KEEP_DIR", str(tmp_path / "keep"))
    monkeypatch.setenv("LLOCKET_STATS_PATH", str(tmp_path / "stats.jsonl"))
    import llama_server
    importlib.reload(llama_server)
    sys.modules.pop("hatchet_worker", None)
    import hatchet_worker as hw
    seen = {}

    def stub(host, model, messages, **kw):
        seen.update(kw)
        return {"message": {"content": "x"}}

    monkeypatch.setattr(hw, "call_ollama", stub)
    monkeypatch.setattr(hw.engines, "engine_version", lambda *a, **k: None)
    stop = lambda: False  # noqa: E731
    out = hw.run_model(hw.GenerateInput(model="m", messages=[]), should_stop=stop)
    assert seen["should_stop"] is stop and out["backend"] == "ollama"
    sys.modules.pop("hatchet_worker", None)
