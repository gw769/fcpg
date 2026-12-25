# FCPG on the SO-101 arm

FCPG (feedback-conditioned proprioceptive grounding) is a few-shot manipulation system for the low-cost SO-101 arm:
pre-trained on public robot recordings, it learns a pick-and-place task from two demonstrations, and it is built to keep
working when a camera is blocked, by reading the pictures it already has through the arm's own joint readings.

> **TODO:** demo picture or video
>
> **TODO:** paper link

The system has four parts. The **FCPG reader** keeps the last three pictures of each camera together with the joint
readings taken with them, and reads them from where the arm is now, so that the policy keeps using what it saw after a
camera loses the view. The Transformer **Actor** turns that and the current joint readings into the arm's next moves.
The **LeWM** world model (built on LeWorldModel) forecasts how the arm will follow a move, from DINOv3-L patches of the
wrist and the external camera and a memory of the last 30 pictures per camera. The **CEM planner** searches around the
Actor's proposal and picks the move that, by the LeWM's forecast, lines the gripper up best with the object. While the
wrist camera sees nothing, it carries the fish's last place in that camera's picture along by the joint readings and aims
there. A **robot service** around them runs the arm.

Training has two stages, for the LeWM and for the reader and Actor alike: an Archive stage on the public recordings,
then a fish stage on two demonstrations of the task, picking up a red toy fish and placing it in a box (the LeWM's fish
stage also uses half-second blocks recorded in the robot's own runs). The exams use data no model was trained on. In
the first, the LeWM forecasts the arm over held-out robot blocks, with both cameras working and with the wrist camera,
the external camera or both blocked for 0.5 to 16 seconds. In the second, it forecasts a held-out demonstration
(demo 3).

This repository holds one version of the system (November 2026): the code, a simulator of our table, and a checkpoint that
runs in the simulator (see [Models](#models)). The planner in it has been tested in the simulator only, not on the arm.

## Results

Every **TODO: 填入实测值** below is a measured number that has not been filled in yet.

### In the simulator

![Two trials of the same scene in the simulator, one with the wrist camera dark](docs/simulator-trial.jpg)

*The same scene twice, from left to right: the start, the grasp, the lift, over the box, let go. Large: the external
camera. Small: the wrist camera.*

200 new scenes, run once with the files of this release: 100 with the fish, the box and the blue tube of the
demonstrations, 100 with one to four other objects on the table as well. A trial counts when the jaws have let go of the
fish and it is in the box.

| System | Fish in the box |
|---|---|
| both cameras working | **TODO: 填入实测值** / 200 |
| wrist camera dark from 6 cm before the fish to the end | **TODO: 填入实测值** / 200 |
| the same, but the fish's last place in the wrist picture is kept still instead of carried along by the joints | **TODO: 填入实测值** / 200 |
| both cameras working, planner without the LeWM's forecast | **TODO: 填入实测值** / 200 |

When the wrist camera goes dark, the pictures it took before are erased as well: what is left is the external camera, the
joints, and the place the planner carries along. The simulated planner knows its wrist camera's position exactly; on the
arm that position comes from a calibration.

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/seen --categories plain layout --indices 20000 20100 --modes control
MUJOCO_GL=egl python scripts/sim_exam_run.py out/dark --categories plain layout --indices 20000 20100 --modes control \
    --dark-from 60                                    # third row: also --kept-still; fourth row: only --no-world-model
```

Everything random: 100 scenes in which the table, the walls and the floor, the places and angles of the fish, the box and
the tube, and all their colours are drawn at random. The demonstrations show a red fish and a brown box on one table.

| Scenes | Fish in the box |
|---|---|
| everything random, both cameras working | **TODO: 填入实测值** / 100 |
| the same scenes, wrist camera dark from 6 cm before the fish to the end | **TODO: 填入实测值** / 100 |
| everything random and the external camera moved, without telling the system | **TODO: 填入实测值** / 100 |

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/random --categories random --indices 0 100 --modes control
MUJOCO_GL=egl python scripts/sim_exam_run.py out/random-dark --categories random --indices 0 100 --modes control \
    --dark-from 60                                    # third row: --categories random_camera, without --dark-from
```

### On the robot

Grasping:

| Fish placement | Successes / trials |
|---|---|
| as in the demonstrations | **TODO: 填入实测值** |
| moved to other positions | **TODO: 填入实测值** |
| turned to other angles | **TODO: 填入实测值** |

| Camera blocked during a trial | Grasping starts to fail after |
|---|---|
| wrist camera | **TODO: 填入实测值** |
| external camera | **TODO: 填入实测值** |
| both cameras | **TODO: 填入实测值** |

| System | Successes / trials |
|---|---|
| full system | **TODO: 填入实测值** |
| without FCPG | **TODO: 填入实测值** |
| without the world model | **TODO: 填入实测值** |

Forecasts of the LeWM:

| Exam | Forecast error |
|---|---|
| held-out robot blocks, both cameras working | **TODO: 填入实测值** |
| held-out robot blocks, wrist camera blocked for 0.5, 1, 2, 4, 8 and 16 s | **TODO: 填入实测值** |
| held-out robot blocks, external camera blocked for 0.5, 1, 2, 4, 8 and 16 s | **TODO: 填入实测值** |
| held-out robot blocks, both cameras blocked for 0.5, 1, 2, 4, 8 and 16 s | **TODO: 填入实测值** |
| held-out robot blocks, no pictures at all (reference) | **TODO: 填入实测值** |
| held-out demonstration (demo 3), first 0.5 s and full 4 s | **TODO: 填入实测值** |

The forecast exams are run with:

```bash
# robot blocks: joint error (robot units) and gripper position error (mm), with and without blocked cameras
python scripts/exam_v21_lewm_robot.py --exam EXAM.pt --memory EXAM-MEMORY.pt --arm-p ARM-P.json \
    --output OUT.json --lewm NAME=CHECKPOINT
# demo 3: joint error over the first 5 steps (0.5 s) and all 40 steps (4 s)
V21_ENCODER=dinov3_vitl16 python scripts/eval_v21_lewm_demo3.py RUN OUTPUT.json NAME=CHECKPOINT
```

## Setup

Python 3.10 and CUDA 12.1; `requirements.txt` lists the versions the release models were trained and served with.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -m pytest tests/
```

The models read DINOv3-L features: set `V21_ENCODER=dinov3_vitl16` (the simulator sets it itself). Training, the forecast
exams and the robot service also need the data and files listed under [Not included](#not-included).

## Models

Put the files of [the release](../../releases/tag/2026.11) into `models/` in this repository, or into any folder that the
environment variable `FCPG_MODELS` names:

| File | What it is |
|---|---|
| `checkpoint/` | the FCPG reader, the Actor and the LeWM (17 million parameters) |
| `object-finder.pt` | finds the fish and the box in both pictures (2 million parameters) |
| `object-finder-references.npz` | what the simulated fish and box look like, and their sizes; made from two scripted demonstrations in the simulator |
| `hold-reference.npz` | where the fish sits between the jaws once it is held, from the two demonstrations on the arm |
| `column-camera.json`, `wrist-calibration.json` | the calibrations of our two cameras |

The DINOv3-L weights come from Meta under their own license. Download `model.safetensors` of
[timm/vit_large_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) (1.2 GB) and save
it as `dinov3-vitl16.safetensors` in the same folder.

Then one trial in the simulator shows whether everything is in place:

```bash
MUJOCO_GL=egl python scripts/sim_trial.py out/trial --device cuda:0        # or --device cpu, some minutes
```

It prints one line per move, ends with `released_over_box, fish in box True`, and leaves the pictures the system saw in
`out/trial/`.

## Simulator

`sim/` is a MuJoCo copy of our table that runs the robot code of this repository in closed loop: the SO-101 with our
fingers, the servo response and both cameras fitted to the real robot, the fish and the box. Its test items come in
eleven groups: one plain, eight that each change one thing (camera position, start pose, wording of the task, light,
background, picture noise, other objects on the table, colours), and two that change the background, all places and all
colours at once, the second with the external camera moved as well.

```bash
MUJOCO_GL=egl python scripts/sim_check_teacher.py out/teacher   # a scripted arm does the task; needs no weights
MUJOCO_GL=egl python scripts/sim_exam_sheet.py out/items.png    # one picture pair per group
```

The closed-loop runs need the files under [Models](#models): `scripts/sim_trial.py` for single trials,
`scripts/sim_exam_run.py` for many scenes, then `scripts/sim_exam_summary.py` to compare the full system with the Actor
alone. Time in the simulator is counted, not measured: every computation takes as long as it did on our machine, however
fast yours is. On another machine single trials can still go differently, because the last digits of the numbers differ.

## Layout

| Folder | Contents |
|---|---|
| `fcpg/` | the library. The system is the `v21_*` modules: `v21_core.py` (reader + Actor + LeWM), `v21_memory.py` (FCPG reader), `v21_full_patch_lewm.py` (LeWM), `v21_picture_memory.py` (the picture memory), `v21_alignment_cem.py` and `v21_grasp_cem.py` (CEM), `wrist_token_memory.py` (carries the fish's last place along by the joints), `v21_object_finder.py` (finds the fish and the box), `model_files.py` (where the weights are), `v21_runtime.py` and `v21_live_service.py` (robot runtime and service). The `prod_v13` ... `prod_v20` modules stay because the v21 code builds on them |
| `scripts/` | the entry points, see below; the other scripts here are modules the entry points import |
| `tests/` | pytest: `python -m pytest tests/`. 163 of about 3,700 tests fail, in 31 files: most of them still stand in for older interfaces of the code. Tests that need a GPU, other weights or an extra package skip |
| `adapters/`, `interfaces/`, `perception/` | the robot hardware (Feetech bus, cameras, safety) and its interfaces |
| `configs/`, `config/` | camera layouts, camera types, task and robot settings |
| `v10/` | the task contract the data loader still reads |
| `sim/` | the simulator, see above; it runs the same robot code |
| `third_party/lewm` | LeWorldModel snapshot (MIT, see its `LICENSE` and `UPSTREAM.md`) |
| `third_party/so_arm100` | SO-ARM100 simulation assets (Apache-2.0, see its `LICENSE`) |

| Entry point | What it does |
|---|---|
| `scripts/train_v21_horizon40.py` | trains the LeWM (`--lewm-only --full-patch-lewm`): an Archive stage on the public recordings, then the fish stage on the two demonstrations and the robot blocks |
| `scripts/train_v21_fcpg_actor.py` | trains the FCPG reader and the Actor: an Archive stage, then the fish stage |
| `scripts/package_v21_fcpg_actor_candidate.py` | packages one fish-stage checkpoint of the Actor |
| `scripts/package_v21_robot_lewm.py` | puts a LeWM into an Actor package and checks it the way the robot service loads it |
| `scripts/serve_so101_v21_research.py` | the robot service (HTTP); `scripts/canary_so101_v21_research.py` checks a service without moving the arm |
| `scripts/exam_v21_lewm_robot.py` | the LeWM's robot exam: forecasts on robot blocks never trained on, with one or both cameras unseen for 0.5 to 16 s |
| `scripts/eval_v21_lewm_demo3.py` | the LeWM's forecast errors on the held-out demonstration (demo 3) and the Archive development rows |
| `scripts/select_v21_camera_layout_sources.py` | the camera table: which recordings train with both cameras and which with the external camera only |
| `scripts/build_v21_dinov3_features.py` | the DINOv3-L features of the recordings (int8 tokens) |

## The checkpoint

| Part | Recipe |
|---|---|
| LeWM | the last 30 pictures per camera (8 tokens each), balanced inputs, the arm's control setting as input, two passes over 1,481,603 Archive rows, then 1,000 fish-stage updates on demonstrations 0 and 1 and the robot blocks; loss = prediction + SIGReg (0.02) |
| FCPG reader and Actor | from scratch on the same recordings (6 passes over the Archive rows), then 8,000 more Archive updates |
| Actor, fish stage | 2,000 updates of 64 rows, half Archive, half fish, with the reader and the LeWM frozen. In about 95% of the fish rows the arm's path of demonstration 0 or 1 is moved by geometry to other places of the fish and the box |
| Object finder | 4,000 updates on frozen DINOv3-L features of the Archive recordings and of demonstrations 0 and 1 |

Demonstration 3 is kept for testing. A recording keeps both cameras when its wrist camera turns like ours, and only its
external camera otherwise.

## Not included

- the data: the DINOv3-L feature store of the recordings, the camera and cue tables, the robot block packs, the parent
  checkpoint and the response pack the trainers read;
- the training code of two steps of the checkpoint: the moved demonstrations of the Actor's fish stage, and the object
  finder;
- what the robot service would need for this checkpoint: it does not compute the checkpoint's target input yet
  (`fcpg/v21_target_token.py`) and refuses to load it;
- configurable paths: some older modules still default to folders on our machines.

## Citation

```bibtex
@misc{TODO_citation_key,
  title  = {TODO: paper title},
  author = {TODO: authors},
  year   = {TODO: year},
  note   = {TODO: venue or arXiv number}
}
```

## License

The code and the files under [Models](#models) are released under the MIT License, see [`LICENSE`](LICENSE). Third-party
parts keep their own licenses:

| Part | License |
|---|---|
| `third_party/lewm` (LeWorldModel) and the code in `fcpg/` adapted from it, such as `v21_lewm_standalone.py` and `regularization.py` | MIT, © 2026 Lucas Maes, see [`third_party/lewm/LICENSE`](third_party/lewm/LICENSE) |
| `third_party/so_arm100` (SO-ARM100) | Apache-2.0, see [`third_party/so_arm100/LICENSE`](third_party/so_arm100/LICENSE) |
| `sim/noise.py`, adapted from [ImageNet-C](https://github.com/hendrycks/robustness) | Apache-2.0 |
| DINOv3 weights, not included here | Meta's DINOv3 License |
