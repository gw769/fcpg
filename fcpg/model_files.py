"""Location of the weights and calibration files: one folder, models/ of this repository unless FCPG_MODELS names
another (README, section "Models").
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get('FCPG_MODELS') or REPO / 'models').expanduser()

CHECKPOINT = MODELS / 'checkpoint'                              # config.json, fish/final.pt: reader, Actor, world model
DINOV3 = MODELS / 'dinov3-vitl16.safetensors'                   # the image features (from Meta, not in the download)
FINDER = MODELS / 'object-finder.pt'                            # object localization in both images
EXTERNAL_FINDER = MODELS / 'external-finder.pt'                 # the same for the external camera at any viewpoint
FINDER_REFERENCES = MODELS / 'object-finder-references.npz'    # appearance and dimensions of the simulated fish and box
HOLD_REFERENCE = MODELS / 'hold-reference.npz'                  # position of the grasped fish in the wrist image
ARM_AND_TABLE = MODELS / 'arm-and-table.json'                   # joint calibration of the arm and table height
HAND_FORECAST = MODELS / 'hand-forecast.pt'                     # end-effector projection for the external image
WRIST_CALIBRATION = MODELS / 'wrist-calibration.json'           # position of the fingertips in the wrist image
# only for the robot service with older models
WRIST_METRIC_CALIBRATION = MODELS / 'wrist-metric-calibration.json'
DINOV3_TEXT = MODELS / 'dinov3-text'
DINOV2_REPOSITORY = MODELS / 'dinov2'
DINOV2 = MODELS / 'dinov2-vits14.pth'
DINOV2_TARGETS = MODELS / 'dinov2-targets'


def named_in(path, name):
    """A file that the calibration file `path` names: with its full path, beside that file, or in this repository."""
    name = Path(name).expanduser()
    for candidate in ([name] if name.is_absolute() else [Path(path).resolve().parent / name, REPO / name]):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'{path} names {name}, which is neither beside it nor in this repository')
