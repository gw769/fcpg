"""Masking of the Actor's image input: as soon as the wrist camera has detected the object, and while no camera delivers
an image.

In 30 % of the Actor's training rows in which the wrist camera shows the fish, both images were present but masked:
features zero, exposures valid (scripts/train_v21_fcpg_actor.py, --cue-only-share). In these rows it learned to act on
the object mask features alone (position relative to the gripper, size, orientation), proprioception and the target. It
receives the same input here as soon as the object is detected in the wrist image. With unmasked images of an object, a
table or a room outside its training distribution, it sometimes stopped above the object with an open gripper and never
closed it.

The same applies to the mask features that the planner remembers while the wrist camera delivers no image
(wrist_token_memory.py): in training, mask features never occurred together with images of the external camera alone,
and with this combination the Actor did not close the gripper either.

While no camera delivers an image, the input is masked as well, without mask features of the current moment. An occluded
camera delivers no valid image, and the last images from before the occlusion remain in the memory: a combination that
occurs in no training row. With it, the Actor transported a fish to the box and never released it.

The same applies while the gripper holds an object that was specified only by two demonstrations (knows_middle): the
Actor learned the release from the fish and its box, and above an unseen container it could hold the object until the
end of the trial. Without images it acts on the positions of object and container.

Only the image input of the Actor is masked: all images in its memory, and one masked image per action segment and
camera while none is delivered, with the joint positions and the time of the segment. The world model and the planner
always use the memory of the actual images, and so does the Actor when its input is unmasked again.

If the container is to the right of the arm, the mirrored state of the Actor is also kept here (fcpg/mirrored_actor.py),
with actual or masked images.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from .v21_memory import VisualObservation

# what an exposure changes in the state (V21ResearchCore.observe)
FIELDS = ('visual_error', 'measurement_available', 'measurement_pending', 'visual_feedback_available',
          'visual_feedback_time', 'visual_feedback_readback_indices')


def any_picture(adapter):
    """Whether a camera delivered an image at the last capture of the owner; True without a capture."""
    endpoint = getattr(getattr(adapter.service, 'owner', None), 'last_endpoint', None)
    available = getattr(getattr(endpoint, 'observation', None), 'measurement_available', None)
    return True if available is None else bool(torch.as_tensor(available).any())


class BlankPictures:
    """Per trial, owned by AlignmentCEMAdapter."""

    def __init__(self):
        self.blind = None                # the Actor's state at the last planning step, if it differs from the runtime's
        self.mirror, self.picture = None, True

    def state(self, core, state, *, picture, cue=False, dispatch=False, mirror=None):
        """The state read by the Actor. image: the actual images, otherwise masked ones; cue: with the object mask
        features of this moment. dispatch: the same images as at the planning step, with newer joint positions.
        mirror: the mirrored state (fcpg/mirrored_actor.py)."""
        if not dispatch and (mirror is not self.mirror or picture != self.picture or not state.history.valid.any()):
            self.blind, self.mirror, self.picture = None, mirror, picture           # another mode, or a new trial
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
            came = state.measurement_available        # without a new image: a masked one at the current joints and time
            before = replace(before, memory=replace(before.memory, features=torch.zeros_like(before.memory.features)))
            look = replace(
                look, features=torch.zeros_like(look.features), measurement_available=torch.ones_like(came),
                q_at_image=torch.where(came[..., None], look.q_at_image, state.q[:, None]),
                image_times=torch.where(came, look.image_times, state.time[:, None]),
                **({} if cue else dict(object_relative=None, place_relative=None)))
        self.blind = core.observe(before, look, state.q, state.time)
        return self.blind

    def _continue(self, state):
        """The current state of the runtime, with the masked images of the last planning step in place of its own
        images."""
        memory = replace(self.blind.memory, current_readback_index=state.memory.current_readback_index)
        return replace(state, memory=memory, pictures=None, **{name: getattr(self.blind, name) for name in FIELDS})

    @staticmethod
    def _newest(state):
        """The images that the runtime has just written into its memory, unchanged."""
        memory = state.memory
        return VisualObservation(
            features=memory.features[:, :, -1], q_at_image=memory.q_at_image[:, :, -1],
            image_times=memory.image_times[:, :, -1], measurement_available=state.measurement_available,
            camera_types=memory.camera_types, object_relative=state.object_relative, place_relative=state.place_relative,
            place_goal=state.place_goal)

    @staticmethod
    def _before_the_newest(state):
        """The state without them. If the memory was full, the image they displaced is lost. (The image memory of the
        LeWM is not used by the Actor.)"""
        def back(values):
            new = state.measurement_available.reshape(len(values), 2, *([1] * (values.ndim - 2)))
            return torch.where(new, torch.cat((torch.zeros_like(values[:, :, :1]), values[:, :, :-1]), 2), values)
        memory = state.memory
        return replace(state, pictures=None, memory=replace(memory, **{name: back(getattr(memory, name)) for name in (
            'features', 'q_at_image', 'image_times', 'valid', 'readback_indices')}))
