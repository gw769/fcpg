"""The wrist camera goes dark while the jaws come near the fish, and stays dark to the end of the trial.

It happens when the open, empty jaws are within start_mm of the fish. That reads the simulation's truth, as the judge does;
no part of the system is told. From then on the camera delivers no picture, and every wrist picture remembered until then
is erased: the reader, the Actor and the world model get nothing of that camera any more. What is left is the external
camera, the joints, and where the wrist last saw the fish, which the planner carries along by the joints
(fcpg/wrist_token_memory.py).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

OPEN_GRIP = 15.                                 # the jaws count as open from this reading on


def keep_still(memory):
    """The place remembered from the wrist picture (fcpg/wrist_token_memory.py) stays as it was, in both ways in which the
    joints would carry it along."""
    memory.move = memory._shown_at = lambda *args, **kw: (None, None, "kept still")


def _zero(tensor, dim=1):
    """The tensor without the wrist camera, the first of the two along dim."""
    if tensor is None:
        return None
    shared = tensor.shape[0] > 1 and tensor.stride(0) == 0      # the planner's candidates share one memory
    one = (tensor[:1] if shared else tensor).clone()
    one.select(dim, 0).zero_()
    return one.expand_as(tensor)


def _pictures(bank):
    if bank is None:
        return None
    fields = {name: _zero(getattr(bank, name)) for name in
              ("features", "q_at_image", "image_times", "valid", "readback_indices") if hasattr(bank, name)}
    if getattr(bank, "ids", None) is not None:
        fields["ids"] = bank.ids.copy()
        fields["ids"][:, 0] = -1
    return replace(bank, **fields)


def _history(history):
    return replace(history, scene_pooled=_zero(history.scene_pooled, dim=2)) if hasattr(history, "scene_pooled") else history


class Blackout:
    def __init__(self, owner, start_mm):
        self.owner, self.start_mm = owner, float(start_mm)
        self.reset()
        core = owner.runtime.core

        def erase_in(target, name, change):
            original = getattr(target, name)

            def erased(*args, **kwargs):
                if self.dark:
                    args, kwargs = change(args, kwargs)
                return original(*args, **kwargs)
            setattr(target, name, erased)

        for name in ("forward", "frame_metadata"):
            erase_in(core.reader, name, lambda args, kwargs: ((_pictures(args[0]), *args[1:]), kwargs))
        erase_in(core, "actor_inputs", lambda args, kwargs: ((self.state(args[0]), *args[1:]), kwargs))
        erase_in(core, "predict", lambda args, kwargs: ((self.state(args[0], read=False), *args[1:]), kwargs))
        erase_in(core.lewm, "forward", self._world_model)

    def reset(self):
        self.dark, self.dark_when_last_seen, self.block, self.checked = False, False, 0, 0

    def begin(self, block):
        """At a block's start -> True when it went dark after the last picture was taken: that block plans from a new one."""
        self.block = self.checked = block
        self._check()
        return self.dark and not self.dark_when_last_seen

    def before_capture(self):
        """The picture at the end of a block is the next block's."""
        if self.owner.runtime.executing and self.checked == self.block:
            self.checked += 1
            self._check()

    def after_capture(self):
        self.dark_when_last_seen = self.dark

    def _check(self):
        if self.dark:
            return
        robot = self.owner.io.robot
        truth = robot.truth()
        away_mm = np.linalg.norm(robot.env.tcp()[0] - np.asarray(truth["fish"])) * 1000.
        self.dark = bool(truth["q"][5] >= OPEN_GRIP and not all(truth["pads"]) and away_mm < self.start_mm)

    def state(self, state, read=True):
        """The runtime's state without the wrist camera; read: the reader looks again at the pictures that are left."""
        if state is None or not self.dark:
            return state
        memory, history = _pictures(state.memory), _history(state.history)
        fields = dict(memory=memory, pictures=_pictures(state.pictures), history=history)
        if read:
            fields["grounding"] = self.owner.runtime.core.reader(memory, state.q, state.time, history,
                                                                 task_ids=getattr(state, "task_ids", None))
        else:
            fields["grounding"] = _zero(state.grounding)
        for name in ("visual_error", "measurement_available", "measurement_pending", "visual_feedback_available",
                     "visual_feedback_time", "visual_feedback_readback_indices"):
            fields[name] = _zero(getattr(state, name))
        for name in ("object_relative", "place_relative"):
            value = getattr(state, name, None)
            fields[name] = None if value is None else value.new_zeros(value.shape)
        return replace(state, **fields)

    @staticmethod
    def _world_model(args, kwargs):
        kwargs, args = dict(kwargs), list(args)
        for name in ("patches", "patch_valid"):
            if name in kwargs:
                kwargs[name] = _zero(kwargs[name])
        if kwargs.get("memory") is not None:
            kwargs["memory"] = _pictures(kwargs["memory"])
        if len(args) > 2:
            args[2] = _history(args[2])
        elif kwargs.get("history") is not None:
            kwargs["history"] = _history(kwargs["history"])
        return tuple(args), kwargs
