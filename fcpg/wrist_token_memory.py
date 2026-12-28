"""Memory of the last observed wrist object token: its (dx, dy) is propagated by proprioception while the wrist image is
missing, or while it shows only a part of an object that was completely visible before.

Uses only the wrist response of the planner (fcpg.v21_alignment_cem.GeometricResponse / WristResponse and
geometric_shift). No additional learned model, no calibration files, and no camera parameters or ground truth of the
simulator. Default OFF on AlignmentCEMAdapter (wrist_token_memory=False).
"""
from __future__ import annotations

from contextlib import contextmanager
import contextvars

import numpy as np

from .v21_alignment_cem import (ARM, IMAGE, NEAR_FISH_MM, OPEN_GRIP, GeometricResponse, WristResponse,
                                geometric_shift, knows_middle, wrist_object_height_m)

MOVED_MM = 20.          # The centre of the visible part of an object is up to about 16 mm from the centre of the whole.
                        # A partial observation further than this from the complete one: the object was displaced
LOOK_NEAR_MM = 60.  # With the gripper further than this from the fish, the median position error of the wrist camera is
                        # 17 to 24 mm, that of the external camera 8 mm; at smaller distances both are equally accurate
                        # (1,700 observations in simulated trials)

_ACTIVE = contextvars.ContextVar('v21_wrist_token_memory_active', default=None)


def _to_numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().double().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def as_token(value):
    """Coerce an 8-element wrist object token to float64 [8], or None."""
    if value is None:
        return None
    out = _to_numpy(value).reshape(-1)
    if out.shape != (8,):
        raise ValueError(f'wrist token must have 8 numbers, got shape {out.shape}')
    return out


def as_q(value):
    """Coerce a 6-joint state vector to float64 [6]."""
    out = _to_numpy(value).reshape(-1)
    if out.shape != (6,):
        raise ValueError(f'joint vector must have 6 numbers, got shape {out.shape}')
    return out


def seen(token):
    """True when `token` is a finite 8-vector marking a visible object (available > 0.5)."""
    return token is not None and bool(np.isfinite(token).all()) and float(token[0]) > .5


def wrist_frame_delivered(adapter):
    """True/False from owner.last_endpoint.observation.measurement_available[0, 0]; None if no endpoint."""
    endpoint = getattr(getattr(adapter.service, 'owner', None), 'last_endpoint', None)
    observation = getattr(endpoint, 'observation', None)
    available = getattr(observation, 'measurement_available', None)
    if available is None:
        return None
    arr = _to_numpy(available)
    if arr.shape != (1, 2):
        raise ValueError(f'measurement_available must be [1, 2], got {arr.shape}')
    return bool(arr[0, 0])


def _newest_wrist_memory_q(state):
    """Exposure joints of the newest valid wrist slot in ActualState.memory, or None."""
    memory = getattr(state, 'memory', None)
    if memory is None or not hasattr(memory, 'valid') or not hasattr(memory, 'q_at_image'):
        return None
    valid = _to_numpy(memory.valid)
    if valid.ndim != 3 or valid.shape[0] < 1 or valid.shape[1] < 1 or valid.shape[2] < 1:
        return None
    if not bool(valid[0, 0, -1]):
        return None
    q = _to_numpy(memory.q_at_image)[0, 0, -1].reshape(-1)
    return q.copy() if q.shape == (6,) and np.isfinite(q).all() else None


def exposure_q(adapter, state):
    """Exposure-time joints for a delivered wrist token: provenance -> newest wrist memory slot -> state.q."""
    owner = getattr(adapter.service, 'owner', None)
    provenance = getattr(owner, 'last_object_token_provenance', None) or {}
    q = provenance.get('q_at_image')
    if q is not None:
        arr = _to_numpy(q).reshape(-1)
        if arr.shape == (6,) and np.isfinite(arr).all():
            return arr, 'finder_provenance_q_at_image'
    mem_q = _newest_wrist_memory_q(state)
    if mem_q is not None:
        return mem_q, 'wrist_memory_newest_slot'
    return as_q(state.q), 'state_q'


def _height_m(adapter):
    return wrist_object_height_m(getattr(adapter, 'task_geometry', None))[0]


def table_place(adapter, q):
    """Position on the table [2] (m) of the object in the wrist image just captured at joints q; None without a wrist
    camera model or without a mask."""
    camera, column = getattr(adapter, 'wrist_camera', None), getattr(adapter, 'column_camera', None)
    record = getattr(getattr(getattr(adapter.service, 'owner', None), 'object_relative', None), 'last_record', None) or {}
    if camera is None or column is None or record.get('cog_px') is None:
        return None
    point = camera.cast(as_q(q), record['cog_px'], float(column.table_z) + _height_m(adapter))
    return None if point is None else np.asarray(point, np.float64)[:2]


def move_token(response, token, q0, q1, *, hold_px=None, jaw_midpoint=None):
    """Propagate the (dx, dy) of an observed wrist token from joints q0 to q1 with the wrist response of the planner.

    Calls `geometric_shift` of GeometricResponse (via `response.kinematics.forward_gripper_poses`) or `.shift` of
    WristResponse. All other token fields are copied unchanged.

    Returns `(moved_token [8] float64, delta_px [2] float64, None)` on success, or `(None, None, reason_str)` when the
    geometric mapping cannot be evaluated."""
    tok = as_token(token)
    if not seen(tok):
        raise ValueError('move_token requires a finite seen 8-number token')
    q0 = as_q(q0)
    q1 = as_q(q1)
    if not (np.isfinite(q0).all() and np.isfinite(q1).all()):
        return None, None, 'non_finite_joints'

    if isinstance(response, WristResponse):
        delta_px = np.asarray(response.shift(q1[:ARM] - q0[:ARM]), dtype=np.float64).reshape(2)
        if not np.isfinite(delta_px).all():
            return None, None, 'non_finite_shift'
        out = tok.copy()
        out[2:4] = tok[2:4] + delta_px / IMAGE
        return out, delta_px, None

    if not isinstance(response, GeometricResponse):
        raise TypeError('move_token requires a GeometricResponse or WristResponse')

    kinematics = response.kinematics
    if kinematics is None or not hasattr(kinematics, 'forward_gripper_poses'):
        return None, None, 'missing_kinematics'
    poses = np.asarray(kinematics.forward_gripper_poses(np.stack((q0, q1), axis=0)), dtype=np.float64)
    if poses.shape != (2, 4, 4) or not np.isfinite(poses).all():
        return None, None, 'non_finite_gripper_pose'

    fitted_jaw = bool(np.any(response.theta[10:12] != 0.))
    if not fitted_jaw:
        # theta[10:12] == 0: geometric_shift takes the absolute letterbox224 fish pixel at q0.
        if hold_px is not None:
            ref = np.asarray(hold_px, dtype=np.float64).reshape(2)
            if not np.isfinite(ref).all():
                return None, None, 'non_finite_hold_reference'
            pixel0 = tok[2:4] * IMAGE + ref
            shift = geometric_shift(response.theta, poses[0:1], poses[1:2], pixel0[None])[0]
            if not np.isfinite(shift).all():
                return None, None, 'ray_missed_table_or_behind_camera'
            delta_px = shift
        else:
            ref_fn = response.jaw if response.jaw is not None else jaw_midpoint
            if ref_fn is None:
                return None, None, 'missing_jaw_reference'
            ref0 = np.asarray(ref_fn(q0), dtype=np.float64).reshape(2)
            ref1 = np.asarray(ref_fn(q1), dtype=np.float64).reshape(2)
            if not (np.isfinite(ref0).all() and np.isfinite(ref1).all()):
                return None, None, 'non_finite_jaw_reference'
            pixel0 = tok[2:4] * IMAGE + ref0
            shift = geometric_shift(response.theta, poses[0:1], poses[1:2], pixel0[None])[0]
            if not np.isfinite(shift).all():
                return None, None, 'ray_missed_table_or_behind_camera'
            delta_px = shift + (ref0 - ref1)
    else:
        # theta[10:12] != 0: geometric_shift adds the fitted jaw midpoint internally, so pass jaw-relative offset.
        if hold_px is None:
            offset_px = tok[2:4] * IMAGE
        else:
            if jaw_midpoint is None:
                return None, None, 'missing_jaw_reference'
            ref = np.asarray(hold_px, dtype=np.float64).reshape(2)
            jaw0 = np.asarray(jaw_midpoint(q0), dtype=np.float64).reshape(2)
            if not (np.isfinite(ref).all() and np.isfinite(jaw0).all()):
                return None, None, 'non_finite_jaw_reference'
            offset_px = tok[2:4] * IMAGE + ref - jaw0
        shift = geometric_shift(response.theta, poses[0:1], poses[1:2], offset_px[None])[0]
        if not np.isfinite(shift).all():
            return None, None, 'ray_missed_table_or_behind_camera'
        delta_px = shift

    out = tok.copy()
    out[2:4] = tok[2:4] + delta_px / IMAGE
    if not np.isfinite(out).all():
        return None, None, 'non_finite_output'
    return out, delta_px, None


@contextmanager
def actor_token_scope(core, token, note=None):
    """Scope an imputed [8] wrist token to V21ResearchCore.actor_inputs on this execution context."""
    handle = _ACTIVE.set((core, np.asarray(token, dtype=np.float64).reshape(8), note))
    try:
        yield
    finally:
        _ACTIVE.reset(handle)


def apply_actor_token(core, current):
    """Called from V21ResearchCore.actor_inputs; returns `current` untouched when no scope is active."""
    active = _ACTIVE.get()
    if active is None or active[0] is not core:
        return current
    if current is None or tuple(current.shape) != (1, 8):
        raise RuntimeError(
            f'wrist_token_memory: expected [1, 8] Actor object token, got '
            f'{None if current is None else tuple(current.shape)}'
        )
    import torch
    replaced = torch.as_tensor(active[1], dtype=current.dtype, device=current.device).reshape(1, 8)
    note = active[2]
    if isinstance(note, dict):
        note['actor_token_replaced'] = note.get('actor_token_replaced', 0) + 1
    return replaced


class WristTokenMemory:
    """Per-trial wrist token memory owned by AlignmentCEMAdapter when wrist_token_memory=True."""
    move = staticmethod(move_token)

    def __init__(self):
        self.reset()

    def reset(self):
        self._memory = None
        self._off = False
        self._plans = 0
        self._active_token = None
        self._active_state = None
        self._last_note = None

    def note_latch(self, holding):
        """Latch memory off for the remainder of the trial once GripLatch holds a grasp."""
        if holding:
            self._off = True

    def active_token_for(self, state):
        """Imputed token active for the current `builder(state, ...)` call, else None."""
        if self._active_token is not None and state is self._active_state:
            return self._active_token
        return None

    def step(self, *, response, q, raw_token, wrist_delivered, fresh=False, dispatch=False,
             latch_holding=False, source_q=None, source_q_from=None, now_s=None,
             hold_px=None, jaw_midpoint=None, open_grip=OPEN_GRIP, place=None, column_place=None,
             cut_off=False, middle_known=True, far=False, project=None):
        """Decide whether to remember or impute for one planning/dispatch step. place: position of raw_token on the
        table (table_place); column_place: position of the object measured by the external camera. A remembered
        observation further than NEAR_FISH_MM from it belonged to something else, and no later wrist image can
        correct it. cut_off: the image shows only a part of the object (close to the camera, a tall one is never
        completely visible); an earlier complete observation by this camera has priority, for an object whose centre
        is known (middle_known) and that was not displaced (MOVED_MM). far: the gripper was further than LOOK_NEAR_MM
        from the object. Once the images stop, a partial or distant observation has lower priority than that of the
        external camera. project(q, place): the pixel at which a position appears at joints q, with a wrist camera
        model; without one, the wrist response of the planner propagates the token.

        Never mutates external state. Returns `(imputed_token [8] float64 or None, note dict)`."""
        if fresh and not dispatch:
            self.reset()
        if not dispatch:
            self._plans += 1
        plans = self._plans
        q = as_q(q)
        raw = as_token(raw_token)
        note = dict(
            applied=False,
            stage='dispatch' if dispatch else 'plan',
            plan_index=plans,
            current_q=q.tolist(),
            token_before=None if raw is None else raw.tolist(),
            wrist_delivered=wrist_delivered,
        )
        if latch_holding:
            self._off = True
        if wrist_delivered is None:
            note['reason'] = 'no_endpoint'
            return None, note
        part = bool(cut_off and middle_known and q[5] >= open_grip and self._seen_whole_at(place))
        if wrist_delivered and not part:
            if seen(raw):
                q0 = q.copy() if source_q is None else as_q(source_q)
                q_src = 'state_q' if source_q is None else (source_q_from or 'provided')
                self._memory = dict(
                    token=raw.copy(),
                    time=None if now_s is None else float(now_s),
                    q=q0,
                    q_source=q_src,
                    plan_index=plans,
                    place=place,
                    whole=not cut_off,
                    exact=not (cut_off or far),
                )
                note['reason'] = 'frame_delivered_token_remembered'
            else:
                note['reason'] = 'frame_delivered_no_fish'
            return None, note
        if self._off:
            note['reason'] = 'off_after_latched_grasp'
            return None, note
        if not q[5] >= open_grip:
            note['reason'] = 'jaws_not_open'
            return None, note
        if self._memory is None:
            note['reason'] = 'never_seen_this_trial'
            return None, note
        if self._memory['place'] is not None and column_place is not None:
            apart_mm = 1000. * float(np.linalg.norm(self._memory['place'] - np.asarray(column_place, np.float64)[:2]))
            if apart_mm > NEAR_FISH_MM:
                note.update(reason='seen_elsewhere_than_by_the_external_camera', apart_mm=apart_mm)
                return None, note
        at = self._memory['place']
        if at is not None and not self._memory['exact'] and column_place is not None:
            at, note['place_from'] = np.asarray(column_place, np.float64)[:2], 'the external camera'
        moved, delta_px, why = (
            self.move(response, self._memory['token'], self._memory['q'], q, hold_px=hold_px, jaw_midpoint=jaw_midpoint)
            if project is None or at is None else
            self._shown_at(project(q, at), hold_px if hold_px is not None else jaw_midpoint(q)))
        if moved is None:
            out, used = self._memory['token'].copy(), 'hold_fallback'
            note['fallback_reason'] = why
        else:
            out = moved
            used = ('camera' if project is not None and at is not None else
                    'geometric' if isinstance(response, GeometricResponse) else 'linear')
            note['delta_px'] = delta_px.tolist()
        if out.shape != (8,) or not np.isfinite(out).all() or not out[0] > .5:
            raise RuntimeError(f'wrist_token_memory: imputed token is not a valid seen 8-vector: {out}')
        note.update(
            applied=True,
            used=used,
            reason='only_a_part_in_the_picture' if part else None,
            source_time=self._memory['time'],
            source_q=self._memory['q'].tolist(),
            source_q_from=self._memory['q_source'],
            age_blocks=plans - self._memory['plan_index'],
            token_after=out.tolist(),
        )
        return out, note

    def _seen_whole_at(self, place):
        """Whether the complete object was observed before, close to the current position of the visible part in the
        image."""
        m = self._memory
        return bool(not self._off and m is not None and m['whole'] and m['place'] is not None and place is not None
                    and 1000. * np.linalg.norm(np.asarray(place) - m['place']) <= MOVED_MM)

    def _shown_at(self, pixel, reference):
        """As move_token, for a centre that appears at `pixel` (letterbox224), relative to the reference pixel."""
        out = self._memory['token'].copy()
        out[2:4] = (np.asarray(pixel, np.float64) - np.asarray(reference, np.float64)) / IMAGE
        if not np.isfinite(out).all():
            return None, None, 'not_in_front_of_the_camera'
        return out, (out[2:4] - self._memory['token'][2:4]) * IMAGE, None

    def begin(self, adapter, state):
        """Prepare one `AlignmentCEMAdapter.builder` invocation -> `(imputed or None, note)`."""
        self._active_token = None
        self._active_state = None
        rt = adapter.service.owner.runtime
        dispatch = bool(getattr(rt, 'recomputing_at_dispatch', False))
        fresh = not bool(state.history.valid.any())
        raw = getattr(state, 'object_relative', None)
        raw_token = None if raw is None else raw.detach().float().cpu().numpy().reshape(-1)
        got = wrist_frame_delivered(adapter)
        src_q, src_q_from, place, far = None, None, None, False
        if got and seen(as_token(raw_token)):
            src_q, src_q_from = exposure_q(adapter, state)
            place = table_place(adapter, src_q)
            if place is not None:
                jaws = np.asarray(adapter.column_camera.jaw(as_q(src_q)[None]), np.float64).reshape(-1)[:2]
                far = bool(1000. * np.linalg.norm(place - jaws) > LOOK_NEAR_MM)
        latch = getattr(adapter, 'latch', None)
        encoder = getattr(getattr(adapter.service, 'owner', None), 'object_relative', None)
        jaw_mid = (
            (lambda qq: np.asarray(encoder.jaw_pair(qq), dtype=np.float64).reshape(2, 2).mean(0))
            if encoder is not None and hasattr(encoder, 'jaw_pair') else None
        )
        imputed, note = self.step(
            response=adapter.response,
            q=state.q,
            raw_token=raw_token,
            wrist_delivered=got,
            fresh=fresh,
            dispatch=dispatch,
            latch_holding=bool(latch is not None and latch.holding),
            source_q=src_q,
            source_q_from=src_q_from,
            now_s=float(state.time.reshape(-1)[0]),
            hold_px=getattr(adapter, 'hold_px', None),
            jaw_midpoint=jaw_mid,
            open_grip=getattr(adapter, 'open_grip', OPEN_GRIP),
            place=place,
            column_place=adapter._column_fish_point(),
            cut_off=bool((getattr(encoder, 'last_record', None) or {}).get('cut_off')),
            middle_known=knows_middle(getattr(adapter, 'task_geometry', None)),
            far=far,
            project=self._project(adapter),
        )
        self._active_token = imputed
        self._active_state = state if imputed is not None else None
        self._last_note = note
        return imputed, note

    @staticmethod
    def _project(adapter):
        """(q, place [2]) -> the pixel at which the centre of the object at this position appears; None without a wrist
        camera model."""
        camera, column = getattr(adapter, 'wrist_camera', None), getattr(adapter, 'column_camera', None)
        if camera is None or column is None:
            return None
        height = float(column.table_z) + _height_m(adapter)
        return lambda q, place: camera.project(q, np.append(place, height)[None])[0]

    def finish(self, record, *, latch=None, dispatch=False):
        """Clear the active token after `builder`/`_at_dispatch`, update latch state, and attach the note."""
        self._active_token = None
        self._active_state = None
        if latch is not None and latch.holding:
            self._off = True
        if isinstance(record, dict) and self._last_note is not None:
            record['wrist_token_memory_dispatch' if dispatch else 'wrist_token_memory'] = self._last_note
        self._last_note = None
