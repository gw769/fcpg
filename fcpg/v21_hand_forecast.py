"""End-effector projection network: predicts the pixel of the external image at which the gripper would appear at a
queried 3D position.

The external camera may have an arbitrary pose, which is neither stored nor estimated: no position, no orientation, no
focal length. The previous release converted a pixel of the external image to a position on the table with a stored
camera pose; after a displacement of the camera, the gripper missed the object.

The planner now works in image coordinates. HandForecast is a small network whose inputs are available in the system
anyway: the DINOv3-L tokens of the image and the positions of the arm's links, computed from the joint readings at
capture time. For a queried position of the gripper it predicts the pixel of this image at which the gripper would
appear there. Since the arm itself is visible in the image, the network can infer the projection from it. It was trained
in simulation on images from random viewpoints to the left of, to the right of and in front of the arm, none of them at
the camera pose of our robot, most of them with other tables, rooms and arm colours (scripts/make_camera_pictures.py,
scripts/train_v21_hand_forecast.py).

HandInPicture provides the two image functions of the planner. project: the prediction. point_on_plane: its inverse, the
position at a given height at which the gripper would appear at a given pixel, obtained by a search over positions until
the prediction matches. Every image is processed independently, so the camera may also move during a trial.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from .v21_alignment_cem import IMAGE, ColumnCamera

SCHEMA = 'v21-hand-forecast-v1'
PATCHES = 196                                   # of a 224 x 224 image
UNIT_M = .3                                     # the network's unit of length
BODIES = ('shoulder', 'upper_arm', 'lower_arm', 'wrist', 'gripper', 'moving_jaw_so101_v1')
WAVES = 6
# the positions the planner may query: x and y from the arm's base, z above the table (m)
PLACES = (np.linspace(-.20, .70, 37), np.linspace(-.65, .65, 53), np.linspace(0., .30, 13))


def arm_points(kinematics, hinges):
    """[8, 3] positions of the arm's six moving links and two fingertips (m, base frame), from its joint angles [6]."""
    with kinematics._forward_lock:
        fixed, moving = np.asarray(kinematics.forward_anchors_qpos(np.asarray(hinges, np.float64)[None]))[0, 1:3]
        at = kinematics.data.xpos               # as forward_anchors_qpos left it
        return np.stack([*(at[kinematics.model.body(name).id].copy() for name in BODIES), fixed, moving])


def waves(points):
    """[..., 3] m -> [..., 39]: positional encoding: each coordinate in the unit of the network, with its sines and
    cosines at six wavelengths."""
    turns = points[..., None] * (torch.pi * 2. ** torch.arange(WAVES, device=points.device))
    return torch.cat((points / UNIT_M, turns.sin().flatten(-2), turns.cos().flatten(-2)), -1)


class Question(nn.Module):
    """One cross-attention block: the queried positions attend to the image patches and the arm's links, not to each
    other."""

    def __init__(self, width, heads):
        super().__init__()
        self.before, self.seen = nn.LayerNorm(width), nn.LayerNorm(width)
        self.look = nn.MultiheadAttention(width, heads, batch_first=True)
        self.think = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, asked, seen):
        seen = self.seen(seen)
        asked = asked + self.look(self.before(asked), seen, seen, need_weights=False)[0]
        return asked + self.think(asked)


class HandForecast(nn.Module):
    """tokens [B, 196, 1024], points [B, 8, 3] (arm_points), places [B, n, 3] (m, base frame) -> pixels [B, n, 2]
    (letterbox224) at which the fingertip midpoint would appear at each position, ahead [B, n] (logit: the position
    is in front of the camera, at most one image width outside its image)."""

    def __init__(self, width=384, layers=6, questions=3, heads=6, dim=1024):
        super().__init__()
        self.config = dict(width=width, layers=layers, questions=questions, heads=heads, dim=dim)
        self.patch = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.patch_at = nn.Parameter(torch.randn(PATCHES, width) * .02)
        self.point = nn.Sequential(nn.Linear(3 * (1 + 2 * WAVES), width), nn.GELU(), nn.Linear(width, width))
        self.which = nn.Parameter(torch.randn(len(BODIES) + 2, width) * .02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0., activation='gelu', batch_first=True,
                                           norm_first=True)
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.place = nn.Sequential(nn.Linear(6 * (1 + 2 * WAVES), width), nn.GELU(), nn.Linear(width, width))
        self.questions = nn.ModuleList(Question(width, heads) for _ in range(questions))
        self.answer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def see(self, tokens, points):
        """The context of the queries: self-attention over the image patches and the arm's links."""
        return self.layers(torch.cat((self.patch(tokens) + self.patch_at, self.point(waves(points)) + self.which), 1))

    def ask(self, seen, points, places):
        now = points[:, None, len(BODIES):].mean(2)                               # fingertip midpoint
        asked = self.place(torch.cat((waves(places), waves(places - now)), -1))
        for question in self.questions:
            asked = question(asked, seen)
        out = self.answer(asked).float()
        return (out[..., :2] + 1.) * IMAGE / 2., out[..., 2]

    def forward(self, tokens, points, places):
        return self.ask(self.see(tokens, points), points, places)


def forecast(model, tokens, points, table_z):
    """The pixels of all PLACES in one image [x, y, z, 2]; NaN where the gripper would not be in front of the camera."""
    device = next(model.parameters()).device
    x, y, z = PLACES
    places = np.stack(np.meshgrid(x, y, table_z + z, indexing='ij'), -1)
    with torch.no_grad():
        pixels, ahead = model(*(torch.as_tensor(np.asarray(v, np.float32), device=device)[None]
                                for v in (tokens, points, places.reshape(-1, 3))))
    pixels = pixels[0].double().cpu().numpy()
    pixels[ahead[0].cpu().numpy() <= 0.] = np.nan
    return pixels.reshape(places.shape[:-1] + (2,))


def _between(axis, at):
    """The two neighbours of each position `at` [n] on an evenly spaced axis, and their weights; positions beyond its
    ends give NaN weights."""
    at = (np.asarray(at, np.float64) - axis[0]) / (axis[1] - axis[0])
    first = np.clip(np.floor(at).astype(int), 0, len(axis) - 2)
    further = np.where((at >= -1e-9) & (at <= len(axis) - 1 + 1e-9), at - first, np.nan)
    return first[:, None] + np.arange(2), np.stack((1. - further, further), 1)


@dataclasses.dataclass(frozen=True)
class HandInPicture(ColumnCamera):
    """The two image functions of the planner, from the predictions for the last external image (owner: it stores the
    tokens and the joint positions of its last exposure). While this camera is occluded, the last image is used;
    before the first one, nothing is visible. There are no camera parameters (ColumnCamera.params)."""
    model: object = None
    owner: object = None

    def _forecast(self):
        tokens = getattr(self.owner, 'last_model_tokens', None)
        if tokens is not None and tokens is not self.__dict__.get('_read') and np.any(tokens[1]):
            hinges = self.to_hinges(np.asarray(self.owner.last_token_joints[1], np.float64)[None])[0]
            object.__setattr__(self, '_pixels', forecast(self.model, tokens[1], arm_points(self.kinematics, hinges),
                                                         self.table_z))
            object.__setattr__(self, '_levels', {})
            object.__setattr__(self, '_read', tokens)
        return self.__dict__.get('_pixels')

    def project(self, points):
        """Positions [n, 3] (base frame) -> the pixels [n, 2] at which the gripper would appear there; NaN where
        unknown."""
        points, pixels = np.asarray(points, np.float64).reshape(-1, 3), self._forecast()
        if pixels is None:
            return np.full((len(points), 2), np.nan)
        (i, a), (j, b), (k, c) = (_between(axis, at) for axis, at in zip(PLACES, (points - [0., 0., self.table_z]).T))
        near = pixels[i[:, :, None, None], j[:, None, :, None], k[:, None, None, :]]
        return np.einsum('ni,nj,nk,nijkp->np', a, b, c, near)

    def _level(self, height_m):
        """The predictions at one height [x, y, 2]."""
        pixels = self._forecast()
        if pixels is None:
            return None
        if height_m not in self._levels:
            (k,), (c,) = _between(PLACES[2], [height_m])
            self._levels[height_m] = np.einsum('k,xykp->xyp', c, pixels[:, :, k])
        return self._levels[height_m]

    def point_on_plane(self, pixel_lb224, height_m):
        """The position [3] at height_m above the table at which the gripper would appear at this pixel; None if there
        is none among PLACES."""
        pixel, level = np.asarray(pixel_lb224, np.float64).reshape(-1), self._level(float(height_m))
        if level is None or pixel.shape != (2,) or not np.isfinite(pixel).all() or not np.isfinite(level).any():
            return None
        x, y, _ = PLACES
        off = np.nan_to_num(np.linalg.norm(level - pixel, axis=-1), nan=np.inf)
        at = np.array([v[i] for v, i in zip((x, y), np.unravel_index(int(off.argmin()), off.shape))])

        def seen(places):
            (i, a), (j, b) = _between(x, places[:, 0]), _between(y, places[:, 1])
            return np.einsum('ni,nj,nijp->np', a, b, level[i[:, :, None], j[:, None, :]])
        step = .002
        for _ in range(8):                                                        # iterative refinement
            here, right, further = seen(at + step * np.array([[0., 0.], [1., 0.], [0., 1.]]))
            slope = np.stack((right - here, further - here), 1) / step
            if not np.isfinite(slope).all() or abs(np.linalg.det(slope)) < 1e-6:
                return None
            move = np.linalg.solve(slope, pixel - here)
            move *= min(1., .06 / max(np.linalg.norm(move), 1e-12))
            at = np.clip(at + move, (x[0], y[0]), (x[-1] - step, y[-1] - step))
        return np.r_[at, self.table_z + float(height_m)] if np.linalg.norm(seen(at[None])[0] - pixel) < .5 else None


def load_hand_forecast(path, device='cpu'):
    blob = torch.load(path, map_location='cpu', weights_only=True)
    if blob.get('schema') != SCHEMA:
        raise ValueError(f'{path} is not a {SCHEMA} file')
    model = HandForecast(**blob['config'])
    model.load_state_dict(blob['state_dict'])
    return model.to(device).eval()


def in_picture(camera, model, owner):
    """camera (ColumnCamera: the arm, and the height of its table) as a HandInPicture of the images captured by the
    owner; the camera pose is discarded."""
    known = {f.name: getattr(camera, f.name) for f in dataclasses.fields(ColumnCamera)}
    return HandInPicture(**dict(known, params=None), model=model, owner=owner)
