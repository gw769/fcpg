"""The planner in the coordinates of the external image, with the predicted projection of the gripper
(fcpg/v21_hand_forecast.py): with exact predictions it localizes every position at any camera pose; no stored camera pose
is used; every image is processed once; while the camera is occluded, the last image is used."""
import types

import numpy as np
import pytest
import torch

from fcpg import model_files
from fcpg.v21_alignment_cem import ColumnCamera
from fcpg.v21_hand_forecast import (BODIES, PLACES, SCHEMA, HandForecast, _between, arm_points, in_picture,
                                    load_hand_forecast)

TABLE = -.03


class Arm:
    """Kinematics with stationary links."""
    _forward_lock = __import__('threading').RLock()
    data = types.SimpleNamespace(xpos=np.arange(3. * len(BODIES)).reshape(-1, 3) / 100.)
    model = types.SimpleNamespace(body=lambda name: types.SimpleNamespace(id=BODIES.index(name)))

    def forward_anchors_qpos(self, hinges):
        return np.zeros((len(hinges), 3, 3)) + np.arange(3.)[:, None]


def camera_at(position, aim, focal=400.):
    """An upright camera at position, directed at aim."""
    forward = np.subtract(aim, position) / np.linalg.norm(np.subtract(aim, position))
    right = np.cross(forward, (0., 0., 1.))
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(forward, right), forward))
    angle = np.arccos((np.trace(rotation) - 1.) / 2.)
    axis = np.array((rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]))
    turn = axis * angle / (2. * np.sin(angle))
    return ColumnCamera(np.r_[turn, -rotation @ np.asarray(position, float), np.log(focal)], (320, 240), (640, 480), TABLE,
                        Arm(), to_hinges=np.radians)


LEFT, RIGHT = camera_at((.63, .24, .33), (.06, .05, TABLE)), camera_at((.50, -.45, .40), (.10, -.03, TABLE))


class Forecasts(torch.nn.Module):
    """A network without error: the exact projection of the camera given by the first number of the first token."""

    def __init__(self, *cameras):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))
        self.cameras, self.asked = cameras, 0

    def forward(self, tokens, points, places):
        assert points.shape == (1, len(BODIES) + 2, 3)
        self.asked += 1
        pixels = self.cameras[int(tokens[0, 0, 0]) - 1].project(places[0].double().numpy())
        ahead = np.isfinite(pixels).all(1) & (np.abs(pixels - 112.) < 336.).all(1)
        return torch.as_tensor(np.nan_to_num(pixels))[None], torch.as_tensor(2. * ahead - 1.)[None]


def exposure(owner, external):
    """The owner captures an image; external: the number of the camera, 0 = occluded."""
    owner.last_model_tokens = np.zeros((2, 196, 1024), np.float16)
    owner.last_model_tokens[1] = external
    owner.last_token_joints = np.zeros((2, 6))


@pytest.mark.parametrize('camera', (LEFT, RIGHT))
def test_right_forecasts_find_every_place(camera):
    owner = types.SimpleNamespace()
    exposure(owner, 1)
    hand = in_picture(LEFT, Forecasts(camera), owner)
    points = np.random.default_rng(0).uniform((.05, -.3, TABLE), (.4, .3, .15), (50, 3))
    np.testing.assert_allclose(hand.project(points), camera.project(points), atol=.3)
    for pixel in ((60., 90.), (112., 120.), (180., 150.)):
        for height in (0., .02, .1):
            np.testing.assert_allclose(hand.point_on_plane(pixel, height), camera.point_on_plane(pixel, height), atol=1e-3)


def test_no_stored_camera_is_read():
    owner = types.SimpleNamespace()
    hand, place = in_picture(LEFT, Forecasts(LEFT), owner), np.array([[.2, .1, TABLE]])
    assert hand.params is None
    assert np.isnan(hand.project(place)).all() and hand.point_on_plane((112., 120.), 0.) is None      # no image yet
    elsewhere = in_picture(RIGHT, Forecasts(LEFT), owner)
    exposure(owner, 1)
    np.testing.assert_array_equal(hand.project(place), elsewhere.project(place))


def test_a_file_without_a_camera_needs_the_forecast(tmp_path):
    import json
    from fcpg.v21_alignment_cem import AlignmentCEMAdapter, GeometricResponse, load_column_camera
    path = tmp_path / 'arm-and-table.json'
    path.write_text(json.dumps(dict(
        schema='v21-arm-and-table-v1', conversion='model_ranges', working_size=[320, 240], raw_size=[640, 480],
        table_z_m=TABLE, model='third_party/so_arm100/Simulation/SO101/so101_new_calib.xml')))
    alone = load_column_camera(path)
    assert alone.params is None and alone.table_z == TABLE
    with pytest.raises((AttributeError, TypeError)):
        alone.project([[.2, .1, TABLE]])                                        # an error instead of a wrong position
    response = GeometricResponse.__new__(GeometricResponse)
    with pytest.raises(ValueError, match='hand_forecast'):
        AlignmentCEMAdapter('shadow', response, box_solid_camera=path)
    assert AlignmentCEMAdapter('shadow', response, box_solid_camera=path, hand_forecast=Forecasts(LEFT)).hand_forecast


def test_every_picture_is_forecast_once_and_a_covered_camera_keeps_the_last():
    owner, forecasts = types.SimpleNamespace(), Forecasts(LEFT, RIGHT)
    hand, place = in_picture(LEFT, forecasts, owner), np.array([[.2, .1, TABLE]])
    exposure(owner, 2)
    for _ in range(3):
        np.testing.assert_allclose(hand.project(place), RIGHT.project(place), atol=.3)
        hand.point_on_plane((112., 120.), .02)
    assert forecasts.asked == 1
    exposure(owner, 0)                                                          # occluded
    np.testing.assert_allclose(hand.project(place), RIGHT.project(place), atol=.3)
    assert forecasts.asked == 1
    exposure(owner, 1)                                                          # displaced during the trial
    np.testing.assert_allclose(hand.project(place), LEFT.project(place), atol=.3)
    np.testing.assert_allclose(hand.point_on_plane((112., 120.), 0.), LEFT.point_on_plane((112., 120.), 0.), atol=1e-3)
    assert forecasts.asked == 2


def test_where_no_jaws_could_be_seen_is_no_place():
    owner = types.SimpleNamespace()
    exposure(owner, 1)
    hand = in_picture(LEFT, Forecasts(LEFT), owner)
    sky = LEFT.project(np.array([[-60., 0., 60.]]))[0]
    assert hand.point_on_plane(sky, 0.) is None
    assert np.isnan(hand.project(np.array([[2., 0., 0.]]))).all()               # outside the range of the queries


def test_between_the_places_asked_for():
    axis = PLACES[0]
    at = np.array([axis[0], .123, .31, axis[-1]])
    index, weight = _between(axis, at)
    np.testing.assert_allclose(weight.sum(1), 1.)
    np.testing.assert_allclose((weight * axis[index]).sum(1), at, atol=1e-12)
    assert np.isnan(_between(axis, [axis[-1] + .01])[1]).all()


def test_the_arm_is_where_its_joints_say():
    path = model_files.REPO / 'third_party/so_arm100/Simulation/SO101/so101_new_calib.xml'
    from fcpg.so101_kinematics import SO101MuJoCoKinematics
    kinematics = SO101MuJoCoKinematics(path)
    still, turned = (arm_points(kinematics, (pan, 0., 0., 0., 0., 0.)) for pan in (0., .5))
    assert still.shape == (len(BODIES) + 2, 3)
    np.testing.assert_allclose(turned[:, 2], still[:, 2], atol=1e-6)            # a rotation of the wrist does not change the height
    assert np.abs(turned[-1] - still[-1]).max() > .05                          # but moves the fingertips


def test_each_place_is_answered_by_itself_and_the_file(tmp_path):
    model = HandForecast(width=32, layers=1, questions=2, heads=2).eval()
    tokens, points, places = torch.randn(1, 196, 1024), torch.randn(1, len(BODIES) + 2, 3), torch.randn(1, 7, 3)
    blob = dict(schema=SCHEMA, config=model.config, state_dict=model.state_dict())
    torch.save(blob, tmp_path / 'forecast.pt')
    with torch.no_grad():
        answers = model(tokens, points, places)
        for a, b in zip(load_hand_forecast(tmp_path / 'forecast.pt')(tokens, points, places), answers):
            torch.testing.assert_close(a, b)
        for a, b in zip(model(tokens, points, places[:, 3:4]), answers):
            torch.testing.assert_close(a, b[:, 3:4], atol=1e-4, rtol=1e-4)
    torch.save(dict(blob, schema='another'), tmp_path / 'other.pt')
    with pytest.raises(ValueError):
        load_hand_forecast(tmp_path / 'other.pt')


def test_what_the_training_marks_as_right_is_what_the_camera_sees():
    from scripts.train_v21_hand_forecast import beside, seen_at
    rows = torch.tensor(np.stack([np.r_[c.rotation.ravel(), c.center, 800.] for c in (LEFT, RIGHT)]))      # at 640 x 480
    places = np.random.default_rng(1).uniform((.05, -.3, TABLE), (.4, .3, .15), (2, 20, 3))
    pixels, slope, ahead = seen_at(rows, torch.tensor(places))
    assert ahead.all()
    for k, camera in enumerate((LEFT, RIGHT)):
        np.testing.assert_allclose(pixels[k], camera.project(places[k]), atol=1e-6)
        moved = torch.tensor(camera.project(places[k] + [.001, -.002, 0.]) - camera.project(places[k]))
        np.testing.assert_allclose(beside(slope[k], moved), np.tile([.001, -.002], (20, 1)), atol=3e-4)


def test_no_training_picture_is_taken_from_where_our_robots_camera_stands():
    from scripts import make_camera_pictures as pictures
    from sim.exam import mirrored_column
    from sim.realcams import column_from_calibration
    base, rng = column_from_calibration(), np.random.default_rng(0)
    there = np.array([c['pos'] for c in (base, mirrored_column(base))])
    places = np.array([pictures.camera_of_picture(rng, base, k, False)['pos'] for k in range(240)])
    assert np.linalg.norm(places[:, None] - there, axis=2).min() > .01
    assert (places[:, 1] > .1).any() and (places[:, 1] < -.1).any()             # left and right of the arm
    np.testing.assert_array_equal(pictures.camera_of_picture(rng, base, 8, True)['pos'], base['pos'])
