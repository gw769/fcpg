"""When the Actor gets blank pictures: once the wrist camera shows the thing or has shown it, and while no camera sees
anything.

In three of ten of the Actor's training rows in which the wrist camera shows the fish, both pictures had arrived and were
blank: features zero, exposures valid (scripts/train_v21_fcpg_actor.py, --cue-only-share). There it learned to go by the
fish's outline alone (where it lies beside the jaws, how large and how turned it is), the joints and the target. It gets
the same here as soon as the wrist picture shows the thing. With the pictures themselves, of a thing, a table or a room
it had not been trained with, it sometimes stood ready over the thing with open jaws and never closed them.

The same for the outline that the planner remembers while the wrist camera gives no picture (wrist_token_memory.py). In
training an outline never came with the pictures of the external camera alone, and with these two the Actor did not close
the jaws either.

While no camera sees anything it gets the same, without an outline of this moment. A covered lens gives no picture at all,
and the last pictures from before the cover stay in the memory: a mixture that was in no training row. With it the Actor
carried a fish to the box and never let go.

The same while the jaws hold a thing that was only shown in two demonstrations (knows_middle): the Actor learned from the
fish and its box when to let go, and over a tray it had never seen it held on to the end. Without pictures it goes by where
the thing and the container are.

The Actor alone gets blank pictures: all those in its memory, and one per block and camera while none arrive, at the joints
and the time of the block. The world model and the planner always go by the memory of the real ones, and so does the Actor
again when it gets pictures.

With the container on the arm's right the Actor's state is kept here as well: all of it left to right
(fcpg/mirrored_actor.py), with the real pictures or the blank ones.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from .v21_memory import VisualObservation

# what an exposure changes in the state (V21ResearchCore.observe)
FIELDS = ('visual_error', 'measurement_available', 'measurement_pending', 'visual_feedback_available',
          'visual_feedback_time', 'visual_feedback_readback_indices')


def any_picture(adapter):
    """Whether a camera delivered a picture at the owner's last capture; True without an owner's capture."""
    endpoint = getattr(getattr(adapter.service, 'owner', None), 'last_endpoint', None)
    available = getattr(getattr(endpoint, 'observation', None), 'measurement_available', None)
    return True if available is None else bool(torch.as_tensor(available).any())


class BlankPictures:
    """Per trial, owned by AlignmentCEMAdapter."""

    def __init__(self):
        self.blind = None                       # the Actor's state at the last plan, where it is not the runtime's
        self.mirror, self.picture = None, True

    def state(self, core, state, *, picture, cue=False, dispatch=False, mirror=None):
        """The state the Actor reads. picture: the real pictures, else blank ones; cue: with the thing's outline of this
        moment. dispatch: the same pictures as at the plan, with newer joints. mirror: everything left to right
        (fcpg/mirrored_actor.py)."""
        if not dispatch and (mirror is not self.mirror or picture != self.picture or not state.history.valid.any()):
            self.blind, self.mirror, self.picture = None, mirror, picture           # another way, or a new trial
        if self.mirror is not None:
            state = self.mirror.state(state)
        elif picture:
            return state
        if dispatch:
            if self.blind is None:
                return state
            return replace(core.observe(self._continue(state), None, state.q, state.time),
                           object_relative=state.object_relative, place_goal=state.place_goal,
                           **(dict(place_relative=state.place_relative) if picture or cue else {}))
        before, look = self._before_the_newest(state) if self.blind is None else self._continue(state), self._newest(state)
        if not picture:
            came = state.measurement_available          # where none came, a blank one at the joints and the time of now
            before = replace(before, memory=replace(before.memory, features=torch.zeros_like(before.memory.features)))
            look = replace(
                look, features=torch.zeros_like(look.features), measurement_available=torch.ones_like(came),
                q_at_image=torch.where(came[..., None], look.q_at_image, state.q[:, None]),
                image_times=torch.where(came, look.image_times, state.time[:, None]),
                **({} if cue else dict(object_relative=None, place_relative=None)))
        self.blind = core.observe(before, look, state.q, state.time)
        return self.blind

    def _continue(self, state):
        """The runtime's state now, with the blank pictures of the last plan in place of its own pictures."""
        memory = replace(self.blind.memory, current_readback_index=state.memory.current_readback_index)
        return replace(state, memory=memory, pictures=None, **{name: getattr(self.blind, name) for name in FIELDS})

    @staticmethod
    def _newest(state):
        """The pictures the runtime has just written into its memory, as they came."""
        memory = state.memory
        return VisualObservation(
            features=memory.features[:, :, -1], q_at_image=memory.q_at_image[:, :, -1],
            image_times=memory.image_times[:, :, -1], measurement_available=state.measurement_available,
            camera_types=memory.camera_types, object_relative=state.object_relative, place_relative=state.place_relative,
            place_goal=state.place_goal)

    @staticmethod
    def _before_the_newest(state):
        """The state without them. If the memory was full, the one that fell out of it for them is gone. (The picture
        memory of the LeWM is none of the Actor's business.)"""
        def back(values):
            new = state.measurement_available.reshape(len(values), 2, *([1] * (values.ndim - 2)))
            return torch.where(new, torch.cat((torch.zeros_like(values[:, :, :1]), values[:, :, :-1]), 2), values)
        memory = state.memory
        return replace(state, pictures=None, memory=replace(memory, **{name: back(getattr(memory, name)) for name in (
            'features', 'q_at_image', 'image_times', 'valid', 'readback_indices')}))
