from __future__ import annotations

import socketserver
import threading

import metrics
import power_guard


class _FakeNut:
    """A NUT server that answers `GET VAR <ups> ups.status` from a settable value."""

    def __init__(self, status="OL"):
        self.status = status
        outer = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                for raw in self.rfile:
                    line = raw.decode().strip()
                    if line.startswith("GET VAR m4ups ups.status"):
                        self.wfile.write(f'VAR m4ups ups.status "{outer.status}"\n'.encode())
                    elif line == "LOGOUT":
                        self.wfile.write(b"OK Goodbye\n")
                        return
                    else:
                        self.wfile.write(b"ERR UNKNOWN-UPS\n")

        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def test_reads_the_status_from_a_nut_server():
    nut = _FakeNut("OL CHRG")
    try:
        assert power_guard.ups_status(f"127.0.0.1:{nut.port}", "m4ups") == "OL CHRG"
        nut.status = "OB DISCHRG"
        assert power_guard.ups_status(f"127.0.0.1:{nut.port}", "m4ups") == "OB DISCHRG"
        assert power_guard.ups_status(f"127.0.0.1:{nut.port}", "nope") is None        # an unknown UPS is an error reply
    finally:
        nut.stop()
    assert power_guard.ups_status(f"127.0.0.1:{nut.port}", "m4ups", timeout=0.5) is None     # a dead server


def test_off_unless_configured_and_enabled():
    assert power_guard.Guard().check()["enabled"] is False
    g = power_guard.Guard("host", "ups", enabled=False, read=lambda s, u: "OB")
    assert g.check() == {"enabled": False, "paused": False, "on_battery": False, "status": None, "since": None}
    assert power_guard.Guard("host", "", enabled=True).enabled is False                 # needs a UPS name too


def test_pauses_on_battery_and_resumes_after_the_delay():
    seen = {"s": "OL"}
    g = power_guard.Guard("h", "u", enabled=True, resume_delay_s=120, ttl_s=10, read=lambda s, u: seen["s"])
    assert g.check(now=1000)["paused"] is False
    seen["s"] = "OB DISCHRG"
    c = g.check(now=1010)
    assert c["paused"] and c["on_battery"] and c["since"] == 1010
    seen["s"] = "OL"
    c = g.check(now=1020)                                      # mains is back, but the pause holds
    assert c["paused"] and not c["on_battery"]
    assert g.check(now=1100)["paused"] is True
    c = g.check(now=1140)                                      # 120 s after the last on-battery reading
    assert c["paused"] is False and c["since"] is None


def test_flickering_power_keeps_one_pause():
    seen = {"s": "OB"}
    g = power_guard.Guard("h", "u", enabled=True, resume_delay_s=120, ttl_s=1, read=lambda s, u: seen["s"])
    g.check(now=0)
    seen["s"] = "OL"
    g.check(now=30)
    seen["s"] = "OB"
    c = g.check(now=60)
    assert c["paused"] and c["since"] == 0                    # the same pause, not a new one


def test_an_unreachable_server_never_pauses():
    g = power_guard.Guard("h", "u", enabled=True, read=lambda s, u: None)
    assert g.check(now=0)["paused"] is False


def test_asks_nut_at_most_every_ttl():
    calls = []
    g = power_guard.Guard("h", "u", enabled=True, ttl_s=10, read=lambda s, u: calls.append(1) or "OL")
    for t in (0, 3, 9):
        g.check(now=t)
    assert len(calls) == 1
    g.check(now=10)
    assert len(calls) == 2


def test_state_file_feeds_the_metrics(tmp_path, monkeypatch):
    q = tmp_path / "queue"
    for st in ("queued", "running", "done", "failed"):
        (q / st).mkdir(parents=True)
    monkeypatch.setattr(metrics, "model_sizes", lambda: [])
    state = str(tmp_path / "power.json")
    metrics._totals.reset()
    assert "llocket_power" not in metrics.render(str(q), str(tmp_path / "stats.jsonl"), state)       # no worker state
    power_guard.write_state({"enabled": True, "paused": True, "on_battery": True, "status": "OB"}, state)
    text = metrics.render(str(q), str(tmp_path / "stats.jsonl"), state)
    assert "llocket_power_paused 1" in text and "llocket_power_on_battery 1" in text
    power_guard.write_state({"enabled": False}, state)
    assert "llocket_power" not in metrics.render(str(q), str(tmp_path / "stats.jsonl"), state)
    power_guard.write_state({"enabled": True, "paused": False}, state, now=1000)
    assert power_guard.read_state(state, now=1100) is not None
    assert power_guard.read_state(state, now=5000) is None                        # a worker that stopped


def test_the_worker_claims_nothing_while_paused_and_resumes(monkeypatch):
    import worker

    class Stop(Exception):
        pass

    seen = {"s": "OB"}
    claims, waits = [], []

    class Wake:
        def wait(self, s):
            waits.append(s)
            if len(waits) == 2:
                seen["s"] = "OL"                       # mains returns (the delay is zero here)
            if len(waits) >= 4:
                raise Stop

    monkeypatch.setattr(worker, "ensure_queue_dirs", lambda: None)
    monkeypatch.setattr(worker, "recover_orphans", lambda: None)
    monkeypatch.setattr(worker, "manager", lambda: None)
    monkeypatch.setattr(worker, "WakeListener", Wake)
    monkeypatch.setattr(worker, "prune_finished", lambda: [])
    monkeypatch.setattr(worker, "claim_next_job", lambda: claims.append(1))
    monkeypatch.setattr(worker.power_guard, "write_state", lambda *a, **k: None)
    monkeypatch.setattr(worker.power_guard.Guard, "from_env", classmethod(
        lambda cls: cls("h", "u", enabled=True, resume_delay_s=0, ttl_s=0, read=lambda s, u: seen["s"])))
    try:
        worker.main()
    except Stop:
        pass
    assert len(waits) == 4 and len(claims) == 2          # two paused passes claimed nothing; then it ran again
