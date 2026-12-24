"""A pytest plugin: tracing time of each CPython test, flag off and on.
measure.py loads it with -p, together with pytest-xdist.

Each test runs several times in both modes in turn, in one worker. The test
framework calls torch._dynamo.reset() before each run, so each time is a first
compile: with the flag on, it includes the time to record the graphs.

The main process writes {test: [[on, passed, seconds], ...]}. The list is empty
for a test that crashed its worker or did not end.
"""

import faulthandler
import gc
import json
import os

import clock
import pytest
from _pytest.runner import runtestprotocol

import torch


KEY = "m_cache_bench"
TIMEOUT = 120  # seconds, for one run of one test
SLOW = 2  # seconds: a test above this runs only twice in each mode


class Worker:
    def __init__(self) -> None:
        self.tracing = clock.TracingClock()
        self.frozen = False

    def run(self, item, on: bool) -> tuple[list, bool]:
        self.tracing.seconds = 0.0
        faulthandler.dump_traceback_later(TIMEOUT, exit=True)
        with torch._dynamo.config.patch(enable_method_specialization=on):
            # nextitem=item keeps the class fixtures for the next run.
            reports = runtestprotocol(item, log=False, nextitem=item)
        faulthandler.cancel_dump_traceback_later()
        ok = all(r.passed and not hasattr(r, "wasxfail") for r in reports)
        return reports, ok

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem) -> bool:
        if not self.frozen:
            gc.collect()
            gc.freeze()  # makes the collection before each run fast
            self.frozen = True
        rows: list[tuple[bool, bool, float]] = []
        reps, ok = int(os.environ["M_CACHE_BENCH_REPS"]), True
        while ok and len(rows) < 2 * reps:
            if len(rows) == 4 and max(s for _, _, s in rows) > SLOW:
                break
            on = len(rows) % 2 == 1
            reports, ok = self.run(item, on)
            rows.append((on, ok, self.tracing.seconds))
        item.session._setupstate.teardown_exact(nextitem)
        reports[-1].user_properties = [(KEY, rows)]
        hook = item.ihook
        hook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
        for r in reports:
            hook.pytest_runtest_logreport(report=r)
        hook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
        return True

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        with clock.no_gc():
            return (yield)


class Main:
    def __init__(self) -> None:
        self.rows: dict[str, list] = {}

    def pytest_runtest_logreport(self, report) -> None:
        rows = self.rows.setdefault(report.nodeid, [])
        for key, value in report.user_properties:
            if key == KEY:
                rows += value

    def pytest_sessionfinish(self) -> None:
        with open(os.environ["M_CACHE_BENCH_OUT"], "w") as f:
            json.dump(self.rows, f)


def pytest_configure(config) -> None:
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(Main())
        return
    # xdist gives a new number to a worker that replaces a crashed one.
    n = int(config.workerinput["workerid"].removeprefix("gw"))
    workers = config.workerinput["workercount"]
    clock.pin(int(os.environ["M_CACHE_BENCH_CPU"]) + n % workers)
    torch.set_num_threads(1)
    config.pluginmanager.register(Worker())
