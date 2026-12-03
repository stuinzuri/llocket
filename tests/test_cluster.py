"""Remote runners (cluster.py, cluster_api.py): leases, expiry, and the first result wins."""
import importlib

import pytest

from test_dependencies import make_job


@pytest.fixture
def c(q):
    lib, _ = q
    import cluster
    importlib.reload(cluster)
    return lib, cluster


def test_claim_takes_the_next_job_with_its_placeholders_filled(c):
    lib, cluster = c
    make_job(lib, "20260101T000000Z-aaaa", "first")
    make_job(lib, "20260101T000001Z-bbbb", "after {{output:20260101T000000Z-aaaa}}",
             depends_on=["20260101T000000Z-aaaa"])
    got = cluster.claim("host-a", now=1000)
    assert got["job"]["id"] == "20260101T000000Z-aaaa" and got["job"]["lease"]["host"] == "host-a"
    assert "token" not in got["job"]["lease"] and got["token"]
    assert cluster.claim("host-b", now=1000) is None                     # the other waits on it
    assert cluster.finish(got["job"]["id"], got["token"], "host-a", {"content": "ONE"})["accepted"]
    nxt = cluster.claim("host-b", now=1001)
    assert nxt["input"]["messages"][0]["content"] == "after ONE"
    assert lib.job_state("20260101T000000Z-aaaa")[0] == "done"


def test_higher_priority_and_standard_lane_go_first(c):
    lib, cluster = c
    make_job(lib, "20260101T000000Z-aaaa", priority=0)
    make_job(lib, "20260101T000001Z-bbbb", priority=5)
    assert cluster.claim("h", now=1)["job"]["id"] == "20260101T000001Z-bbbb"


def test_a_lost_lease_puts_the_job_back_and_the_first_result_wins(c):
    lib, cluster = c
    make_job(lib, "20260101T000000Z-aaaa")
    a = cluster.claim("host-a", now=1000)
    assert cluster.heartbeat(a["job"]["id"], a["token"], now=1000 + cluster.LEASE_S - 1)
    later = 1000 + 3 * cluster.LEASE_S
    assert not cluster.heartbeat(a["job"]["id"], a["token"], now=later)
    b = cluster.claim("host-b", now=later)                                # reaped, then taken again
    assert b["job"]["id"] == a["job"]["id"] and b["job"]["attempts"] == 1
    # host-a kept working through its outage and is back first: its result is kept
    assert cluster.finish(a["job"]["id"], a["token"], "host-a", {"content": "from a"})["accepted"]
    out = cluster.finish(b["job"]["id"], b["token"], "host-b", {"content": "from b"})
    assert not out["accepted"] and "already done" in out["why"]
    state, path = lib.job_state(a["job"]["id"])
    job = lib.read_json(path, "job.json")
    assert state == "done" and lib.read_json(path, "output.json")["content"] == "from a"
    assert job["ran_on"] == "host-a" and [r["kept"] for r in job["late_results"]] == [True, False]
    assert [l["ended"] for l in job["leases"]] == ["expired", "superseded"]


def test_only_the_lease_holder_can_fail_a_job_and_retries_are_capped(c):
    lib, cluster = c
    make_job(lib, "20260101T000000Z-aaaa")
    a = cluster.claim("host-a", now=1)
    assert not cluster.fail(a["job"]["id"], "not-the-token", "boom")["accepted"]
    assert cluster.fail(a["job"]["id"], a["token"], "boom")["status"] == "queued"
    b = cluster.claim("host-a", now=2)
    assert cluster.fail(b["job"]["id"], b["token"], "no point", retry=False)["status"] == "failed"
    assert lib.job_state(b["job"]["id"])[0] == "failed"


def test_start_leases_a_named_job_and_says_why_it_cant(c):
    lib, cluster = c
    make_job(lib, "20260101T000000Z-aaaa")
    got = cluster.start("20260101T000000Z-aaaa", "host-a", now=1)
    assert got["job"]["lease"]["host"] == "host-a"
    with pytest.raises(cluster.LeaseError, match="running"):
        cluster.start("20260101T000000Z-aaaa", "host-b", now=2)


def test_a_pick_policy_can_hold_a_job_for_another_host(c):
    lib, cluster = c
    make_job(lib, "20260101T000000Z-aaaa")
    assert cluster.claim("slow", pick=lambda jobs, host: [] if host == "slow" else [j["id"] for j in jobs]) is None
    assert cluster.claim("fast", pick=lambda jobs, host: [j["id"] for j in jobs])["job"]["lease"]["host"] == "fast"


def test_runner_routes_need_the_token(q, monkeypatch):
    lib, _ = q
    from fastapi import HTTPException
    monkeypatch.setenv("LLOCKET_RUNNER_TOKEN", "s3cret")
    import api
    importlib.reload(api)
    import cluster
    importlib.reload(cluster)
    import cluster_api
    importlib.reload(cluster_api)
    make_job(lib, "20260101T000000Z-aaaa", "hello")
    for bad in (None, "s3cret", "Bearer nope"):
        with pytest.raises(HTTPException) as e:
            cluster_api.runner_claim(cluster_api.Host(host="h"), authorization=bad)
        assert e.value.status_code == 401
    auth = "Bearer s3cret"
    got = cluster_api.runner_claim(cluster_api.Host(host="h"), authorization=auth)
    assert got["input"]["messages"][0]["content"] == "hello"
    job_id, token = got["job"]["id"], got["token"]
    seen = api.get_job(job_id)
    assert seen["status"] == "running" and seen["lease"]["host"] == "h"         # clients see it as before
    assert "token" not in seen["lease"] and "token" not in api.list_jobs(status="running")[0]["lease"]
    assert cluster_api.runner_heartbeat(job_id, cluster_api.Beat(token=token), authorization=auth)["held"]
    out = cluster_api.runner_result(job_id, cluster_api.Result(token=token, host="h", output={"content": "hi there"}),
                                    authorization=auth)
    assert out["accepted"]
    done = api.get_job(job_id)
    assert done["status"] == "done" and done["output"]["content"] == "hi there" and done["ran_on"] == "h"
    assert cluster_api.runner_claim(cluster_api.Host(host="h"), authorization=auth).status_code == 204
    with pytest.raises(HTTPException) as e:
        cluster_api.runner_start(job_id, cluster_api.Host(host="h"), authorization=auth)
    assert e.value.status_code == 409 and "done" in e.value.detail


def test_events_and_last_contact_are_counted_per_host(c):
    lib, cluster = c
    make_job(lib, "20260101T000000Z-aaaa")
    a = cluster.claim("host-a", now=1000)
    cluster.reap_expired(now=1000 + 3 * cluster.LEASE_S)
    b = cluster.claim("host-b")
    cluster.finish(a["job"]["id"], a["token"], "host-a", {"content": "x"})
    cluster.finish(b["job"]["id"], b["token"], "host-b", {"content": "y"})
    assert cluster.COUNTS == {("claimed", "host-a"): 1, ("expired", "host-a"): 1, ("claimed", "host-b"): 1,
                              ("kept", "host-a"): 1, ("dropped", "host-b"): 1}
    lines = "\n".join(cluster.runner_metrics())
    assert 'llocket_runner_events_total{event="expired",host="host-a"} 1' in lines
    assert 'llocket_runner_last_seen_seconds{host="host-b"}' in lines
    h = cluster.health()
    assert h["ok"] and set(h["runners"]) == {"host-a", "host-b"}


def test_purge_holds_the_cluster_lock(q):
    # a purge must not land between a finish's output write and its move to done/
    import api
    importlib.reload(api)
    import cluster
    importlib.reload(cluster)
    import cluster_api
    importlib.reload(cluster_api)
    assert api.JOB_LOCK is cluster._lock
