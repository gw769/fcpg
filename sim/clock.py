"""A virtual clock, so that a trial's timing is the same on every computer, however fast it is.

The robot code reads the time in many places: the age of a plan, the 10 Hz commands, the moment of every picture. In the
simulation it reads this clock instead, which moves only by the waits the code asks for and by a fixed cost for every
operation (SECONDS). The costs are those of the operations on an A100 GPU that ran three trials at a time.
"""
from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext

SECONDS = dict(read=.002, write=.0005, camera=.007,             # the servo bus and one picture
               encode=.052, targets=.026,                       # the picture features and the object finders
               plan=.170, rebase=.033, feedback=.007,           # a plan, moved to the newest pose, and its comparison
               dispatch_builder=.009, dispatch_reader=.0035,    # what the runtime recomputes just before it sends
               dispatch_predict=.0032, dispatch_gate=.0175)
START = 1000.


class Clock:
    def __init__(self):
        self.restart()

    def restart(self):
        self.now, self.phase, self.dispatching = START, None, False

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += max(0., float(seconds))

    sleep = advance

    def wait(self, event, seconds):
        """threading.Event.wait in this clock's time."""
        if not event.is_set():
            self.advance(seconds)
        return event.is_set()

    @contextmanager
    def operation(self, name):
        previous, self.phase = self.phase, name
        try:
            yield
        finally:
            self.advance(SECONDS[name])
            self.phase = previous


class _Time:
    """The time module as the robot code sees it."""

    def __init__(self, clock):
        self.monotonic, self.sleep = clock, clock.sleep

    def __getattr__(self, name):
        return getattr(time, name)


def run_on(owner, module, clock):
    """Let the owner (scripts/canary_so101_v21_research.TrialOwner, whose module is `module`) and its runtime live by the
    clock, and give each of their operations its cost."""
    runtime, core = owner.runtime, owner.runtime.core
    module.time = _Time(clock)
    capture = module.capture_actual_views
    if not hasattr(capture, "clocked"):
        def clocked(*args, **kwargs):
            return capture(*args, **{"clock": module.time.monotonic, **kwargs})
        clocked.clocked = True
        module.capture_actual_views = clocked
    runtime.clock = clock

    def costs(target, method, name, when=lambda: True):
        original = getattr(target, method)

        def timed(*args, **kwargs):
            with clock.operation(name) if when() else nullcontext():
                return original(*args, **kwargs)
        setattr(target, method, timed)

    costs(owner.model_tokens, "encode", "encode")
    for method, name in (("plan", "plan"), ("rebase_pending", "rebase"), ("complete", "feedback")):
        costs(runtime, method, name)
    for method in ("plan", "rebase_pending"):                   # ready when its cost has passed
        planned = getattr(runtime, method)

        def ready(*args, _planned=planned, **kwargs):
            result = _planned(*args, **kwargs)
            if runtime.pending is not None:
                runtime.pending_ready_time_s = clock()
            return result
        setattr(runtime, method, ready)
    # the models' calls inside a plan are part of its cost; those at dispatch, and those outside any operation, are not
    alone = lambda: clock.dispatching or clock.phase is None
    costs(core, "predict", "dispatch_predict", alone)
    costs(core.reader, "forward", "dispatch_reader", alone)
    costs(runtime, "_recompute_commands", "dispatch_builder", lambda: clock.dispatching)
    costs(runtime, "_physical", "dispatch_gate", lambda: clock.dispatching and clock.phase == "dispatch")
    begin = runtime.begin_execution

    def begin_execution(*args, **kwargs):
        previous, clock.phase, clock.dispatching = clock.phase, "dispatch", True
        try:
            return begin(*args, **kwargs)
        finally:
            clock.phase, clock.dispatching = previous, False
    runtime.begin_execution = begin_execution
