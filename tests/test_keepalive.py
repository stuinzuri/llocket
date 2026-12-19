import time

import keepalive


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_the_deadline_stays_a_stall_window_ahead_while_work_goes_on():
    clock, added = Clock(), []
    k = keepalive.Keepalive(added.append, stall_s=900, max_run_s=6 * 3600, clock=clock)
    assert k.deadline == 1900
    clock.t += 60
    assert k.tick() == 60 and k.deadline == 1960
    clock.t += 300
    k.tick()
    assert k.deadline == clock.t + 900 and sum(added) == clock.t - 1000


def test_it_never_extends_past_the_longest_run():
    clock, added = Clock(), []
    k = keepalive.Keepalive(added.append, stall_s=900, max_run_s=1200, clock=clock)
    clock.t += 1000
    k.tick()
    assert k.deadline == 1000 + 1200
    clock.t += 500
    assert k.tick() == 0 and k.deadline == 2200 and sum(added) == 300


def test_a_short_longest_run_is_the_first_timeout():
    assert keepalive.first_timeout(900, 300) == 300
    assert keepalive.first_timeout(900, 3600) == 900


def test_a_failed_refresh_is_made_up_on_the_next_tick():
    clock, added, fail = Clock(), [], [True]

    def refresh(s):
        if fail[0]:
            raise ConnectionError("engine away")
        added.append(s)

    k = keepalive.Keepalive(refresh, stall_s=900, max_run_s=6 * 3600, clock=clock)
    clock.t += 60
    assert k.tick() == 0 and k.deadline == 1900
    fail[0] = False
    clock.t += 60
    assert k.tick() == 120 and k.deadline == clock.t + 900


def test_the_thread_refreshes_while_inside_and_stops_after():
    added, t = [], [0.0]

    def clock():
        t[0] += 100
        return t[0]

    with keepalive.Keepalive(added.append, stall_s=900, max_run_s=10 ** 9, every_s=0.01, clock=clock):
        time.sleep(0.1)
    n = len(added)
    time.sleep(0.05)
    assert n > 0 and len(added) == n
