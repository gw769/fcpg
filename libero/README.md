# FCPG on LIBERO

The four components of the [SO-101 version](../README.md), trained for the Franka arm of LIBERO (seven joints, parallel-jaw gripper): the
FCPG **reader**, which reads out stored images conditioned on the joint positions; the Transformer **Actor**; the world model **LeWM**; and
the **CEM** planner. This folder is an independent package and does not import the package in the repository root.

| Benchmark | Episodes | Success rate | Actor only |
| --- | --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), four suites, 50 initial states per task | 2,000 | 98.2 % (1963) | |
| [LIBERO-Occ](https://github.com/litsh/Libero-Occ), occluder between the external camera and the target object | 2,000 | 89.5 % (1790) | 88.8 % (1776) |
| [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus), 10,030 perturbed variants of the 40 tasks | 10,030 | 96.3 % (9654) | |

These are the results of the released models; every episode was evaluated once. The [main README](../README.md#results-on-public-benchmarks)
compares them with other methods and lists the differences in experimental conditions. The most important one: the models were trained on
about 57,000 synthetic demonstrations, nearly 30 times the number provided with LIBERO.

## Installation

Linux with one NVIDIA GPU. We used Python 3.11, PyTorch 2.8 and the versions in [requirements.txt](requirements.txt).

```bash
pip install -r requirements.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO && export PYTHONPATH=$PWD/LIBERO:$PYTHONPATH
```

At the first import LIBERO asks for its folders and writes them to `~/.libero/config.yaml` (or to the folder given by `LIBERO_CONFIG_PATH`).

- **LIBERO-plus** is a modified copy of LIBERO with the same package name: install it in a separate environment in place of LIBERO, and
  follow its README for the additional assets and for ImageMagick.
- **LIBERO-Occ** consists of scene files and initial states only: write a second `config.yaml` in which `bddl_files` and `init_states` point
  to its folders, keep all other entries, and set `LIBERO_CONFIG_PATH` to it.

**Models.** Download `fcpg-libero-models.zip` from [the release 2026.12-libero](https://github.com/gw769/fcpg/releases/tag/2026.12-libero)
and extract it to `models/`.

| File | Parameters | Content |
| --- | --- | --- |
| `actor.pt` | 22,962,952 | FCPG reader and Actor |
| `lewm.pt` | 10,613,776 | world model |
| `finder.pt` | 1,931,528 | object localization in the wrist image |
| `place.pt` | 2,722,058 | offset of the grasped object from its goal position |
| `in_view.pt` | 2,006,312 | which of the 40 tasks are consistent with the initial images (used only for the paraphrased instructions of LIBERO-plus) |
| `planner.json`, `words.json` | | parameters of the planner; similarity of the paraphrased instructions of LIBERO-plus (stored as hashes only) to each task |

Images are encoded by a frozen DINOv3 ViT-L/16. Its weights are not redistributed here: obtain
[facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) under its own license and set
`DINOV3` to the folder that contains `model.safetensors`.

## Evaluation

```bash
DINOV3=/path/to/dinov3 python serve.py /tmp/fcpg.sock --models models &      # all networks, about 6 GB of GPU memory
python exam.py libero --server /tmp/fcpg.sock --models models --out out/libero --workers 20
```

`exam.py occ` and `exam.py plus` run the other two benchmarks. Every worker simulates one arm and needs about 1 GB of memory; 20 workers
evaluate the 2,000 episodes of LIBERO in about half an hour. A repeated call resumes an interrupted evaluation. `--suites`, `--tasks`,
`--episodes` and `--part K/N` select a subset; `--actor-only` disables the planner, `--no-lewm` replaces the LeWM prediction by the
assumption of perfect tracking.

## Method

Every 0.5 s the policy receives the images of the wrist and the external camera (320 x 240) and the joint positions, and outputs commands
for the next four seconds, of which the first five (0.5 s) are executed. No other information is read from the simulator during an episode:
no object poses, no depth, no segmentation.

- **Reader** (`model.Reader`). 32 queries per camera attend to the 300 patches of each of its last three images. The key of a patch encodes
  its image position, the joint positions at capture time, the joint displacement since then, and the age of the image. The readout is
  computed twice, with and without the most recent image; the difference indicates to the Actor how the observation deviates from the
  expectation.
- **Actor** (`model.Actor`). A Transformer with 4 + 4 layers. The gripper opening is excluded from its input, so that it has to infer from
  the images whether an object is grasped.
- **World model** (`model.LeWM`). From the commands and joint positions of the last three 0.5 s segments and all patches of both cameras it
  predicts the actual joint positions after each command, including tracking lag, blocked motion, and a gripper held open by an object.
- **Planner** (`planner.py`). One small network localizes the target object in the wrist image, a second one estimates the offset of the
  grasped object from its goal position. The planner shifts the next five commands by up to 3 cm in the horizontal plane and obtains the
  resulting joint positions from the LeWM. The forward kinematics of the arm and the mounting pose of the wrist camera (MuJoCo model of the
  Franka arm) then give the object position in the future wrist image. The planner selects the shift that brings the object between the
  fingers or above its goal position; until one of these conditions is met, closing or opening of the gripper is suppressed. The nominal
  object position between the fingers was measured per object category in the LIBERO demonstrations.

## Training

An episode is stored as a folder, see [fcpg_libero/data.py](fcpg_libero/data.py) for its content. Further episodes can be recorded with the
released policy:

```bash
python exam.py libero --server /tmp/fcpg.sock --models models --out out/record --record data        # stores successful episodes
python labels.py data --models models                                      # training labels of the two small networks of the planner
DINOV3=/path/to/dinov3 python extract.py data                              # images -> patch features

python train_actor.py  --data data --settings models/actor.pt --out out/actor
python train_actor.py  --data data more --settings models/actor.pt --init out/actor/actor.pt --share more=0.15 \
    --recovery-fraction more=0.7 --steps 12000 --lr 5e-5 --warmup 500 --out out/actor2        # additional type of demonstration
python train_lewm.py   --data data more --settings models/lewm.pt --out out/lewm
python train_finder.py --data data --planner models/planner.json --out out/finder.pt
python train_place.py  --data data --goal-positions places.json --out out/place.pt
python train_in_view.py --data data --vocabulary models/words.json --out out/in_view.pt
```

Training of the released models:

| Network | Initialization and data | Steps, batch size | Remarks |
| --- | --- | --- | --- |
| reader and Actor, phase 1 | random; 53,546 episodes | 100,000, batch size 256 | single training run; the final checkpoint is used, without checkpoint selection |
| reader and Actor, phase 2 | phase 1; 19,400 of the same episodes and 3,181 with obstacles | 12,000, batch size 256 | final checkpoint; 21 % of the samples are from the episodes with obstacles, half of which start from a blocked arm |
| LeWM | random; 12,000 of the 53,546 episodes and 1,989 with obstacles | 40,000, batch size 64 | single training run, final checkpoint |
| object localization | 12,622 episodes, 98,770 images | 8,000, batch size 128 | |
| offset from the goal position | 51,320 images, 37,426 of them rendered by `labels.py` | 6,000, batch size 256 | |
| task consistency | initial images of 9,600 episodes | 3,000, batch size 96 | |

The 53,546 episodes were generated in the scenes of LIBERO by a scripted expert with access to the simulator state. It replays successful
trajectories (rollouts of an earlier version, which had been trained on the 1,956 original LIBERO demonstrations), transformed to the
current object poses, verifies success and retries otherwise. Table, wall and floor textures, illumination, external camera pose, image
noise, initial joint positions, object positions and additional objects were randomized; the policy observes these variations only through
the images. Part of the episodes start with an error of an earlier policy, which the expert then corrects. In the 3,181 additional episodes,
solid obstacles stand between the external camera and the objects; the expert avoids them or retreats when the arm is blocked.

**No data of LIBERO-plus or LIBERO-Occ were used**: no scenes, no objects, no textures. The demonstrations were, however, designed with
knowledge of the failures of earlier versions in these benchmarks. The scripted expert and the episodes are not part of the release. The
training programs are cleaned versions of those used for the released models. Trained from random initialization on the same 1,288 episodes,
both gave equivalent results: after 1,500 steps the error of the next five commands on held-out episodes was 2.21 and 2.19 (in units of the
typical step size).

## Notes and limitations

- Evaluation is not bitwise reproducible, because the batch composition of the policy server affects floating-point rounding. Of 448
  episodes that were evaluated a second time with the released package, 428 had the same outcome as in the reported evaluation; 10 succeeded
  only in the first and 10 only in the second evaluation.
- The sensor noise of LIBERO-plus is defined for images of 256 x 256 pixels. Here the same functions are applied to images of 320 x 240, see
  [plus_noise.py](fcpg_libero/plus_noise.py).
- Instructions are mapped to one of the 40 tasks. Instructions other than these 40 and their paraphrases in LIBERO-plus are not supported.
- The arm can still be blocked by obstacles: 35 of the 159 failures on the Long suite of LIBERO-Occ are of this kind.
- Object localization is sensitive to unknown objects close to the target. In the milk task of LIBERO-Occ a black book stands next to the
  milk, and at close range the network responds to the book. With the planner 24 of these 50 episodes succeed, with `--actor-only` all 50.
  The training images of this network contain no unknown objects close to the target.
- On the LIBERO tasks, planner and LeWM contribute little to this Actor, which was trained on 57,000 demonstrations; see the [ablation
  study](../README.md#ablation-study).

## Licenses

Code and models in this folder: MIT, as the rest of the repository. LIBERO and LIBERO-Occ are under the MIT License; the repository of
LIBERO-plus does not specify a license, and no part of it is included here. DINOv3 has its own
[license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). LeWM: [arXiv 2603.19312](https://arxiv.org/abs/2603.19312);
SIGReg: [arXiv 2511.08544](https://arxiv.org/abs/2511.08544).
