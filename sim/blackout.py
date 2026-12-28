"""Loss of the wrist camera near the target object, to the end of the trial, with its image memory cleared.

The onset is when the open, empty gripper is within start_mm of the object, determined from the ground truth of the
simulation, as the success criterion; the system is not notified. From then on the camera delivers no image, and all
stored wrist images are cleared: the reader, the Actor and the world model receive nothing from this camera any more.
What remains is the external camera, proprioception, and the last object position observed in the wrist image, which the
planner propagates by forward kinematics (fcpg/wrist_token_memory.py).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

OPEN_GRIP = 15.                                 # the gripper counts as open above this reading


def keep_still(memory):
    """Ablation: the object position remembered from the wrist image (fcpg/wrist_token_memory.py) stays fixed in the
    image, in both places where it would be propagated by proprioception."""
    memory.move = memory._shown_at = lambda *args, **kw: (None, None, "kept still")


def _zero(tensor, dim=1):
    """The tensor with the wrist camera, the first of the two along dim, set to zero."""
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
        """At the start of an action segment -> True if the onset occurred after the last image was captured: this
        segment is planned from a new observation."""
        self.block = self.checked = block
        self._check()
        return self.dark and not self.dark_when_last_seen

    def before_capture(self):
        """The image captured at the end of a segment is the observation of the next one."""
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
        """The state of the runtime without the wrist camera; read: the reader reads out the remaining images again."""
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
