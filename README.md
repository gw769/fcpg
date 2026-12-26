# FCPG on the SO-101 arm

FCPG (feedback-conditioned proprioceptive grounding) is a few-shot manipulation system for the low-cost SO-101 arm:
pre-trained on public robot recordings, it learns a pick-and-place task from two demonstrations, and it is built to keep
working when a camera is blocked, by reading the pictures it already has through the arm's own joint readings.

**[Project page with videos](https://gw769.github.io/fcpg/)**

![Two simulated trials: the external camera is moved again and again; both cameras are covered](docs/demo.gif)

*Two trials in the simulator, with things and containers no model was trained on. Left: about every 6 seconds the
external camera suddenly stands somewhere else, and nothing tells the system. Right: after the first move both cameras
are covered to the end. The small pictures are what the system gets. The pauses for planning are left out.*

The system has four parts. The **FCPG reader** keeps the last three pictures of each camera together with the joint
readings taken with them, and reads them from where the arm is now, so that the policy keeps using what it saw after a
camera loses the view. The Transformer **Actor** turns that and the current joint readings into the arm's next moves.
The **LeWM** world model (built on LeWorldModel) forecasts how the arm will follow a move, from DINOv3-L patches of the
wrist and the external camera and a memory of the last 30 pictures per camera. The **CEM planner** searches around the
Actor's proposal and picks the move that, by the LeWM's forecast, lines the gripper up best with the object. While the
wrist camera sees nothing, it carries the fish's last place in that camera's picture along by the joint readings and
aims there. The external camera may stand anywhere to the left, to the right or in front of the arm, and is not
calibrated: a small network forecasts where in its picture the arm's own jaws would be seen, and the planner sends them
to where that is the place of the object. A **robot service** around them runs the arm.

Training has two stages, for the LeWM and for the reader and Actor alike: an Archive stage on the public recordings,
then a fish stage on two demonstrations of the task, picking up a red toy fish and placing it in a box (the LeWM's fish
stage also uses half-second blocks recorded in the robot's own runs). The exams use data no model was trained on. In
the first, the LeWM forecasts the arm over held-out robot blocks, with both cameras working and with the wrist camera,
the external camera or both blocked for 0.5 to 16 seconds. In the second, it forecasts a held-out demonstration
(demo 3).

This repository holds one version of the system: the code, a simulator of our table, and a checkpoint that runs in the
simulator (see [Models](#models)). The planner in it and the networks that read the external camera have been tested in
the simulator only, not on the arm.

## Results

All numbers below were measured with the files of this release. The version was frozen before anybody looked at the
simulated scenes of the tables, and it ran every scene once. Four trials in which the software stopped itself count as
failures.

### In the simulator

![Two trials of the same scene in the simulator, one with the wrist camera dark](docs/simulator-trial.jpg)

*The same scene twice, from left to right: the start, the grasp, the lift, over the box, let go. Large: the external
camera. Small: the wrist camera.*

200 new scenes, run once with the files of this release: 100 with the fish, the box and the blue tube of the
demonstrations, 100 with one to four other objects on the table as well. A trial counts when the jaws have let go of the
fish, the arm has gone back up the way it came down, and the fish lies in the box without a finger at it.

| System | Fish in the box |
|---|---|
| both cameras working | 199 / 200 |
| wrist camera dark from 6 cm before the fish to the end | 197 / 200 |
| the same, but the fish's last place in the wrist picture is kept still instead of carried along by the joints | 74 / 200 |
| both cameras working, planner without the LeWM's forecast | 196 / 200 |

When the wrist camera goes dark, the pictures it took before are erased as well: what is left is the external camera,
the joints, and the place the planner carries along. The simulated planner knows its wrist camera's position exactly; on
the arm that position comes from a calibration.

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/seen --categories plain layout --indices 20100 20200 --modes control
MUJOCO_GL=egl python scripts/sim_exam_run.py out/dark --categories plain layout --indices 20100 20200 --modes control \
    --dark-from 60                                    # third row: also --kept-still; fourth row: only --no-world-model
```

Everything random: 100 scenes in which the table, the walls and the floor, the places and angles of the fish, the box
and the tube, and all their colours are drawn at random. The demonstrations show a red fish and a brown box on one
table.

| Scenes | Fish in the box |
|---|---|
| everything random, both cameras working | 99 / 100 |
| the same scenes, wrist camera dark from 6 cm before the fish to the end, its earlier pictures erased | 99 / 100 |
| the same scenes, external camera covered from the first half second to the end | 96 / 100 |
| the same scenes, both cameras covered from 6 cm before the fish to the end | 97 / 100 |
| the same scenes, both cameras covered from the first half second to the end | 95 / 100 |
| everything random and the external camera moved, without telling the system | 98 / 100 |
| the same scenes as before: the camera taken to be where our robot's stands, one object finder for both cameras | 71 / 100 |
| everything random and the external camera anywhere: to the left, to the right or in front of the arm | 92 / 100 |
| the same, and about every 6 seconds during the trial the camera suddenly stands somewhere else | 97 / 100 |
| everything random, left and right exchanged: the box on the arm's right, the external camera on the other side | 72 / 74 |
| left and right exchanged, both cameras covered from 6 cm before the fish to the end | 71 / 74 |

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/random --categories random --indices 300 400 --modes control
MUJOCO_GL=egl python scripts/sim_exam_run.py out/random-dark --categories random --indices 300 400 --modes control \
    --dark-from 60
# covered cameras: --cover external or both, and --cover-from 60 to begin 6 cm before the fish
# the external camera moved: --categories random_camera; as before, with the camera taken to be where our robot's stands
# and one object finder for both cameras: --stored-camera --one-finder
# the external camera anywhere: --categories random_anywhere, moving during the trial: also --camera-moves-every 5 (moved
# before the first picture that is taken after 5 seconds)
# left and right exchanged: --categories random_mirrored
# (some scenes cannot be exchanged, because the arm cannot take up the exchanged start pose; the count says how many ran)
```

Nobody tells the system that the external camera was moved, or is moving, and that camera is not calibrated: its
position is neither stored nor measured nor computed, and the arm makes no extra motion for it. The system compares
inside the picture, the way one reaches for a thing by looking at one's own hand. The hand forecast
(`fcpg/v21_hand_forecast.py`) looks at every new external picture by itself, at its DINOv3-L patches and at where the
joints say the parts of the arm are. Asked for a place the jaws could go to, it says at which pixel of this picture they
would be seen there. The planner tries such places until the forecast lies on the thing, and measures the container the
same way: by the places at which the jaws would be seen at its corners. The network has learned this from pictures of
the simulator alone, with the camera, the table, the room, the light and the arm's colours at random
(`scripts/make_camera_pictures.py`), on table surfaces that no test scene has. None of them was taken from where our
robot's camera stands: with such pictures the network learned that one place by heart, and gave the right answers for it
even when it was shown another picture.

From another side a thing also looks different. The external camera therefore has an object finder of its own: the one
of both cameras, trained further on pictures of the simulator from all sides (`scripts/make_finder_pictures.py`). They
show the fish, the paper box, and things and containers stuck together at random from simple bodies; the 13 kinds of
things and six kinds of containers of the test scenes below are not among them.

In both demonstrations of the fish stage the box stands on the arm's left. With the container on the right the Actor
therefore gets the whole scene left to right, the way half of its Archive training rows were mirrored: the joints, the
pictures on their grid of patches, the cues and the target. Its answer is mirrored back (`fcpg/mirrored_actor.py`). The
LeWM and the planner go by the scene as it is, and with the container on the left nothing changes.

![Six external pictures from all sides with forecast places on the table](docs/hand-forecast.jpg)

*Six pictures of test scenes, picked at random: another camera position, table, room and arm colour in each. Orange: the
pixels at which the network says the jaws would be seen at places on the table 7 cm apart. White rings: where they would
be.*

How far beside a place on the table the jaws would go to be seen at the forecast pixel, on average over the part of the
table that lies within the arm's reach and in the picture:

| Pictures of test scenes | Hand forecast | Camera taken to be where our robot's stands |
|---|---|---|
| external camera there (no training picture was taken from that place) | 6.0 mm | 1 mm |
| external camera moved | 6.5 mm | 61 mm |
| external camera anywhere | 8.1 mm | 192 mm |
| external camera anywhere, tables, rooms and arm colours it has never seen | 9.0 mm | 192 mm |
| picture and arm mirrored | 13.7 mm | |
| control: the picture of another scene | 205 mm | |
| control: the arm wiped out of the picture | 21 mm | |

The last three rows ask whether the network looks at the picture or repeats what it learned. A mirrored picture must give
the mirrored places (not quite as well: the arm itself is not symmetric), and with the picture of another scene the
forecasts must be wrong. With the arm wiped out of the picture they get worse, but do not fail: the table is still there,
and so is the gap where the arm was.

Another thing and another container in every scene: 100 scenes, random as above, with 13 kinds of things (cube, block,
cylinder, hexagon, ball, cone, stone, L, T, mug, bottle, bar, disk) and six kinds of containers (box, tray, bowl, plate,
basket, mat), each in its own size and colour. Nothing is trained with them. The system sees two demonstrations by a
scripted arm with that thing and that container, on the table of the first demonstrations, and takes from them how both
look, how large they are, how the thing was held, and from how high the jaws came down on it and let go of it
(`sim/demonstrations.py`). The outlines of the two in the pictures of the demonstrations come from the simulator; in
real demonstrations somebody, or a program, has to mark them. In the scene the two look as they did there; everything
else is random.

A covered camera, here and above, delivers a dark, flat picture. The system has to notice that in the picture itself;
what the camera saw before stays in its memory: only "wrist camera dark" erases it. The LeWM and the planner always go
by the real pictures, those of this moment and those in the memory.

The Actor gets the pictures while it looks for the thing. Once the wrist camera shows it, the Actor goes by its outline
alone (where it lies beside the jaws, how large and how turned it is), the joints and the target, and gets blank
pictures, as in three of ten of its training rows with the fish in the wrist picture (`fcpg/blank_pictures.py`). With
the pictures of a thing, a table or a room it had not been trained with, it sometimes stood ready over the thing with
open jaws and never closed them. The same holds for the outline remembered from before the wrist camera was covered. The
Actor also gets blank pictures while neither camera sees anything, and while the jaws hold a thing it was not trained
with: it learned over the fish's box when to let go, and over another container it can hold on to the end.

Once the wrist camera is covered, the planner goes by where it last saw the thing, carried along by the joints
(`fcpg/wrist_token_memory.py`). It does the same close to a high thing that does not fit into the wrist picture any
more. If that last look showed only a part of the thing, or was taken from more than 6 cm away, the place measured in
the external camera's picture counts instead: from there it is the more exact of the two. The planner also keeps the
direction in which the wrist camera last saw the thing lie, until a grasp; when no camera has shown that for six plans
near the thing, it closes the jaws as if the thing lay across them. A thing that slips out of the jaws over the
container while both cameras are covered counts for the system as let go there: nothing could show it where else to
look.

| Scenes | Thing in the container |
|---|---|
| both cameras working | 82 / 100 |
| wrist camera covered from the first half second to the end | 77 / 100 |
| external camera covered from the first half second to the end | 78 / 100 |
| both cameras covered from 6 cm before the thing to the end | 69 / 100 |
| both cameras covered from the first half second to the end | 74 / 100 |
| the external camera moved, without telling the system | 79 / 100 |
| the same scenes as before: the camera taken to be where our robot's stands, one object finder for both cameras | 58 / 100 |
| the external camera anywhere: to the left, to the right or in front of the arm | 83 / 100 |
| the same, and about every 6 seconds during the trial the camera suddenly stands somewhere else | 86 / 100 |
| left and right exchanged: the container on the arm's right, the external camera on the other side | 82 / 97 |
| left and right exchanged, both cameras covered from 6 cm before the thing to the end | 78 / 97 |
| the thing and the container in other colours than in the demonstrations | 74 / 100 |
| control: shown the demonstrations of another thing and container | 1 / 100 |
| control: the thing invisible to both cameras | 0 / 100 |

In the one success of the first control the system had been shown a bar and a plate, and it put a bottle into a bowl:
both things are long, both containers are round.

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/things --categories new_things --indices 200 300 --modes control
MUJOCO_GL=egl python scripts/sim_exam_run.py out/things-both --categories new_things --indices 200 300 --modes control \
    --references out/things/references --cover both   # or wrist, external; --cover-from 60 begins 6 cm before the thing
# the external camera moved: --categories new_things_camera (as before: --stored-camera --one-finder), anywhere:
# new_things_anywhere (moving during the trial: also --camera-moves-every 5); left and right exchanged:
# new_things_mirrored; other colours: new_things_color
# the two controls: --shown-instead 1, --invisible
```

### On the robot's own recordings

This version of the system has not been run on the arm, so there are no grasping results from the arm here. The LeWM has
been tested on recordings of the arm: 535 half-second steps of autonomous runs on a later day than any it was trained
on, some of them with a blue tube instead of the fish. It gets the joint readings, the five commands and its memory as
the robot held them, and forecasts the joints over the step. To block a camera for a time, its pictures from that last
stretch of time are left out of the memory and its older ones stay. The table gives the error of the forecast gripper
position on the 132 steps whose memory holds pictures of both cameras. The same recordings had served before to choose
between versions of the LeWM: they are new to the model, not to us.

| Blocked for | 0.5 s | 1 s | 2 s | 4 s | 8 s | 16 s |
|---|---|---|---|---|---|---|
| wrist camera | 2.71 mm | 2.71 mm | 2.70 mm | 2.67 mm | 2.65 mm | 2.63 mm |
| external camera | 2.97 mm | 2.97 mm | 2.98 mm | 3.08 mm | 3.27 mm | 3.58 mm |
| both cameras | 2.94 mm | 2.94 mm | 2.94 mm | 3.05 mm | 3.07 mm | 3.24 mm |

With all pictures the error is 2.77 mm, with none 3.16 mm. Without a model it is 14.3 mm if the arm is
taken to have reached every command, and 18.1 mm if it is taken to stay where it was. The joint error lies between
0.29 and 0.32 units in all these conditions (an arm joint spans -100 to 100, the gripper 0 to
100). On the held-out demonstration (demo 3) it is 0.30 units over the first 0.5 s and 0.49 over 4 s.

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

The models read DINOv3-L features: set `V21_ENCODER=dinov3_vitl16` (the simulator sets it itself). Training, the
forecast exams and the robot service also need the data and files listed under [Not included](#not-included).

## Models

Put the files of [the release](../../releases/tag/2026.12) into `models/` in this repository, or into any folder that
the environment variable `FCPG_MODELS` names:

| File | What it is |
|---|---|
| `checkpoint/` | the FCPG reader, the Actor and the LeWM (17 million parameters) |
| `object-finder.pt` | finds the fish and the box in both pictures (2 million parameters) |
| `external-finder.pt` | the same for the external camera, trained further on pictures from all sides |
| `object-finder-references.npz` | what the simulated fish and box look like, and their sizes; made from two scripted demonstrations in the simulator |
| `hold-reference.npz` | where the fish sits between the jaws once it is held, from the two demonstrations on the arm |
| `hand-forecast.pt` | says where in an external picture the jaws would be seen at a place (17 million parameters) |
| `arm-and-table.json` | how the arm's joint readings turn into angles, and the height of the table; nothing about a camera |
| `wrist-calibration.json` | where the fingertips are in the wrist picture |

The DINOv3-L weights come from Meta under their own license. Download `model.safetensors` of
[timm/vit_large_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) (1.2 GB) and
save it as `dinov3-vitl16.safetensors` in the same folder.

Then one trial in the simulator shows whether everything is in place:

```bash
MUJOCO_GL=egl python scripts/sim_trial.py out/trial --device cuda:0        # or --device cpu, some minutes
```

It prints one line per move, ends with `released_over_box, fish in box True`, and leaves the pictures the system saw in
`out/trial/`.

## Simulator

`sim/` is a MuJoCo copy of our table that runs the robot code of this repository in closed loop: the SO-101 with our
fingers, the servo response and both cameras fitted to the real robot, the fish and the box. Its test items come in
eighteen groups: one plain, eight that each change one thing (camera position, start pose, wording of the task, light,
background, picture noise, other objects on the table, colours), four that change the background, all places and all
colours at once (the second with the external camera moved as well, the third with left and right exchanged, the fourth
with the external camera anywhere), the same four again with another thing to pick up and another container, and one
with these two in other colours than in their demonstrations.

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
| `fcpg/` | the library. The system is the `v21_*` modules: `v21_core.py` (reader + Actor + LeWM), `v21_memory.py` (FCPG reader), `v21_full_patch_lewm.py` (LeWM), `v21_picture_memory.py` (the picture memory), `v21_alignment_cem.py` and `v21_grasp_cem.py` (CEM), `wrist_token_memory.py` (carries the fish's last place along by the joints), `v21_object_finder.py` (finds the fish and the box), `v21_hand_forecast.py` (where in an external picture the jaws would be seen at a place), `blank_pictures.py` (when the Actor gets blank pictures), `mirrored_actor.py` (the Actor with the container on the arm's right), `model_files.py` (where the weights are), `v21_runtime.py` and `v21_live_service.py` (robot runtime and service). The `prod_v13` ... `prod_v20` modules stay because the v21 code builds on them |
| `scripts/` | the entry points, see below; the other scripts here are modules the entry points import |
| `tests/` | pytest: `python -m pytest tests/`. About 155 of 3,790 tests fail, in about 30 files: most of them still stand in for older interfaces of the code. Tests that need a GPU, other weights or an extra package skip |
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
| `scripts/make_camera_pictures.py` | pictures of the simulator with the external camera at random places, for the hand forecast |
| `scripts/train_v21_hand_forecast.py` | trains the hand forecast on them |
| `scripts/make_finder_pictures.py` | such pictures with the outlines of made-up things and containers, for the external camera's object finder |
| `scripts/train_v21_external_finder.py` | trains that finder further on them |

## The checkpoint

| Part | Recipe |
|---|---|
| LeWM | the last 30 pictures per camera (8 tokens each), balanced inputs, the arm's control setting as input, two passes over 1,481,603 Archive rows, then 1,000 fish-stage updates on demonstrations 0 and 1 and the robot blocks; loss = prediction + SIGReg (0.02) |
| FCPG reader and Actor | from scratch on the same recordings (6 passes over the Archive rows), then 8,000 more Archive updates |
| Actor, fish stage | 2,000 updates of 64 rows, half Archive, half fish, with the reader and the LeWM frozen. In about 95% of the fish rows the arm's path of demonstration 0 or 1 is moved by geometry to other places of the fish and the box |
| Object finder | 4,000 updates on frozen DINOv3-L features of the Archive recordings and of demonstrations 0 and 1 |
| External camera's object finder | the object finder, 12 more passes over 24,372 pictures of 2,031 random scenes of the simulator from all sides, with the fish, the paper box and made-up things and containers |
| Hand forecast | 293,800 pictures of 14,950 random scenes of the simulator, 13,950 of them with another table, room and arm colour in every picture; in about one of six pictures the arm stands at the pose a trial starts from, or near it; every 50th scene kept aside; 25 passes over their frozen DINOv3-L features |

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
@misc{bu2026fcpg,
  title        = {{FCPG} on the {SO-101} Arm: Code, Simulator and Checkpoint},
  author       = {Bu, Fanyang},
  year         = {2026},
  howpublished = {\url{https://github.com/gw769/fcpg}}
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
