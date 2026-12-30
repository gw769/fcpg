"""The external camera can have an object finder of its own; the wrist camera keeps the first one. And the pictures it learns
from show nothing that the exam asks for."""
import numpy as np
import torch

from fcpg.v21_object_finder import LearnedBoxFinder, LearnedColumnFinder, ObjectFinder
from scripts import make_finder_pictures as pictures
from scripts import train_v21_external_finder as training
from sim import exam, objects


def finder(says):
    """A finder that finds the box everywhere, or nowhere."""
    model = ObjectFinder(width=16, blocks=1, encoder='dinov3_vitl16', centre_presence=True, centre_anchor='mask64').eval()
    with torch.no_grad():
        for last in (model.head[-1], model.pres_mlp[-1]):
            last.weight.zero_()
            last.bias.fill_(says)
    return model, {}


def test_each_camera_asks_its_own_finder():
    tokens, told = np.ones((196, 1024), np.float32), dict(wrist=np.ones(1024), column=np.ones(1024))
    one = LearnedBoxFinder('one', references=told, loaded=finder(-9.))
    two = LearnedBoxFinder('one', references=told, loaded=finder(-9.), column_loaded=finder(9.))
    assert [one.record(tokens, view)['visible'] for view in ('wrist', 'column')] == [False, False]
    assert [two.record(tokens, view)['visible'] for view in ('wrist', 'column')] == [False, True]
    assert two.last_prob['column'].min() > .99 and two.last_prob['wrist'].max() < .01


def test_the_other_finder_confirms_a_localization_below_the_presence_threshold():
    tokens, unsure = np.ones((196, 1024), np.float32), finder(9.)
    with torch.no_grad():
        unsure[0].pres_mlp[-1].bias.fill_(-9.)                                  # a mask, but no object present
    alone = LearnedColumnFinder('own', reference=np.ones(1024), loaded=unsure).record(tokens)
    assert alone['visible'] is False and 'confirmed' not in alone
    for says in (9., -9.):
        both = LearnedColumnFinder('own', reference=np.ones(1024), loaded=unsure, second=(finder(says)[0], None))
        seen = both.record(tokens)
        assert seen['visible'] is False and ('confirmed' in seen) == (says > 0.)
        if says > 0.:
            assert seen['confirmed']['visible'] is True and np.isfinite(seen['confirmed']['cog_px']).all()


def test_made_up_things_stay_on_the_table_and_apart():
    for seed in range(40):
        rng = np.random.default_rng(seed)
        thing, container = pictures.made_up_thing(rng), pictures.made_up_container(rng, .045)
        assert thing['kind'] not in objects.OBJECT_KINDS and len(thing['geoms']) >= 2
        assert .01 < thing['height'] < .06 and thing['half_extent'] < .09
        corners = exam._rectangle(thing)
        assert np.abs(corners).max() < .075                                    # its middle is where it is laid down
        walls = [g for g in container['geoms'] if g['type'] == 'box']
        assert len(walls) in (3, 5, 6, 7, 8) and container['height'] <= .111
        assert all(np.hypot(*g['pos'][:2]) < container['half_extent'] for g in walls)


def recordings(folder, grasps=12, each=3):
    """Encoded real images as --recordings expects them, with random features."""
    rng = np.random.default_rng(0)

    def images(name, n):
        np.save(folder / f'{name}_tokens.npy', rng.standard_normal((n, 196, 1024)).astype(np.float16))
        cover = np.zeros((n, 64, 64), np.uint8)
        cover[:, 20:30, 20:30] = 255
        np.save(folder / f'{name}_cover.npy', cover)
    images('archive', grasps * each)
    held_out = np.arange(grasps) == 0
    np.savez(folder / 'archive.npz', grasp=np.repeat(np.arange(grasps), each), keep=np.ones(grasps * each, bool),
             grasp_usable=np.ones(grasps, bool), grasp_exam=held_out,
             grasp_collection=np.array([f'c{i % 3}' for i in range(grasps)]),
             grasp_description=rng.standard_normal((grasps, 1024)).astype(np.float16),
             grasp_reference=(100. + np.arange(grasps))[:, None].repeat(1024, 1).astype(np.float32))
    images('column', 9)
    np.savez(folder / 'column.npz', episode=np.repeat((0, 1, 3), 3))


def test_real_images_enter_with_their_own_reference_and_without_held_out_ones(tmp_path):
    recordings(tmp_path)
    real = training.Recordings(tmp_path, 'cpu')
    assert len(real.archive[0]) == 33 and len(real.object[0]) == 6
    tokens, told, masks = real.batch()
    n = training.REAL_BATCH
    assert len(tokens) == len(told) == len(masks) == sum(n.values())
    shown = masks.flatten(1).sum(1) > 0.
    own, end = shown[:n['own']], n['own'] + n['other'] + n['target']
    assert own.all() and not shown[n['own']:end].any()
    assert (told[:n['own'], 0] > 100.5).all()                                        # never the held-out grasp
    assert shown[end:].tolist() == [True] * n['object'] + [False] * n['object_absent']
    model = ObjectFinder(width=16, blocks=1, encoder='dinov3_vitl16', centre_presence=True, centre_anchor='mask64')
    assert np.isfinite(float(model.forward_full(tokens[:4], told[:4])['mask_logits'].sum()))
