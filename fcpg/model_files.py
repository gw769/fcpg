"""Where the weights and calibration files are: one folder, models/ of this repository unless FCPG_MODELS names another
(README, section "Models")."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get('FCPG_MODELS') or REPO / 'models').expanduser()

CHECKPOINT = MODELS / 'checkpoint'                              # config.json, fish/final.pt: reader, Actor, world model
DINOV3 = MODELS / 'dinov3-vitl16.safetensors'                   # the picture features (from Meta, not in the download)
FINDER = MODELS / 'object-finder.pt'                            # finds the fish and the box in both pictures
EXTERNAL_FINDER = MODELS / 'external-finder.pt'                 # the same for the external camera, from any side
FINDER_REFERENCES = MODELS / 'object-finder-references.npz'     # what the simulated fish and box look like, and their sizes
HOLD_REFERENCE = MODELS / 'hold-reference.npz'                  # where the fish sits between the jaws once held
ARM_AND_TABLE = MODELS / 'arm-and-table.json'                   # the arm's joint conversion and the height of the table
HAND_FORECAST = MODELS / 'hand-forecast.pt'                     # where the jaws would be seen in that camera's picture
WRIST_CALIBRATION = MODELS / 'wrist-calibration.json'           # where the fingertips are in the wrist picture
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
