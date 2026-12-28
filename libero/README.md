# FCPG on LIBERO

The same four parts as in the [SO-101 version](../README.md), for LIBERO's Franka arm with seven joints and a two-finger jaw: a **reader** (FCPG)
that ties what the cameras saw to where the joints were, a Transformer **Actor**, a **world model** (LeWM) and a small **planner** (CEM). This folder
stands by itself: it does not import the package next door.

| benchmark | episodes | success | the Actor alone |
| --- | --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), four suites, 50 start states of each task | 2,000 | 98.2 % (1963) | |
| [LIBERO-Occ](https://github.com/litsh/Libero-Occ), something stands between the external camera and the target | 2,000 | 89.5 % (1790) | 88.8 % |
| [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus), 10,030 variants of the 40 tasks | 10,030 | 96.3 % (9654) | |

These are the numbers of the released models, each benchmark taken once. How they compare with other methods, and under which
different conditions, is said in the [main README](../README.md#on-libero-occ-a-public-test-under-occlusion). In short: the models learned from
about 57,000 demonstrations that a program made in the simulator, nearly 30 times as many as come with LIBERO.

## Install

Linux, one NVIDIA card. We used Python 3.11, PyTorch 2.8 and the versions in [requirements.txt](requirements.txt).

```bash
pip install -r requirements.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO && export PYTHONPATH=$PWD/LIBERO:$PYTHONPATH
```

LIBERO asks for its folders at the first import and writes them to `~/.libero/config.yaml` (or to the folder in `LIBERO_CONFIG_PATH`).

- **LIBERO-plus** is a changed copy of LIBERO with the same name: use another environment with it in the place of LIBERO, and
  follow its README for the additional assets and for ImageMagick.
- **LIBERO-Occ** brings only scene files and start states: write a second `config.yaml` in which `bddl_files` and `init_states`
  point to its folders and everything else stays, and set `LIBERO_CONFIG_PATH` to it.

**Models.** Download `fcpg-libero-models.zip` from [the release 2026.12-libero](https://github.com/gw769/fcpg/releases/tag/2026.12-libero) and unpack it to `models/`.

| file | numbers | what it is |
| --- | --- | --- |
| `actor.pt` | 22,962,952 | reader and Actor |
| `lewm.pt` | 10,613,776 | world model |
| `finder.pt` | 1,931,528 | finds the thing to pick up in the wrist picture |
| `place.pt` | 2,722,058 | sees how far the held thing is from its place |
| `in_view.pt` | 2,006,312 | which of the 40 tasks fit the first pictures (LIBERO-plus's reworded instructions only) |
| `planner.json`, `words.json` | | settings of the planner; how well LIBERO-plus's reworded instructions (only their hashes are kept) fit each task |

The pictures are read by DINOv3 ViT-L/16, frozen. Its weights are not ours to pass on: get
[facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) under its own licence and set
`DINOV3` to the folder with `model.safetensors`.

## Run

```bash
DINOV3=/path/to/dinov3 python serve.py /tmp/fcpg.sock --models models &      # all networks, about 6 GB on the card
python exam.py libero --server /tmp/fcpg.sock --models models --out out/libero --workers 20
```

`exam.py occ` and `exam.py plus` take the other two. Every worker is one simulated arm with about 1 GB of memory; 20 of them ask the 2,000 episodes of
LIBERO in about half an hour. A second call goes on where the first stopped. `--suites`, `--tasks`, `--episodes` and `--part K/N` ask
less; `--actor-only` leaves the planner out, `--no-lewm` lets it take every command for reached.

## How it works

Every half second the arm gets both pictures (wrist and external, 320 x 240) and its own joints, and answers with commands for the next four
seconds; the first five, half a second, are carried out. Nothing else is read from the simulator during a task: no positions of things, no
depth, no segmentation.

- **Reader** (`model.Reader`). 32 questions for each camera read the 300 patches of its last three pictures. The address of a patch says where in the
  picture it lies, where the joints were when the picture was taken, how far they have moved since, and how old it is. It is read twice, with
  and without the newest picture: the difference tells the Actor what has changed against what was to be expected.
- **Actor** (`model.Actor`). A Transformer with 4 + 4 layers. It is not told how far the jaw is open, so that it has to look whether it holds something.
- **World model** (`model.LeWM`). From the last three half seconds of commands and joints and all patches of both cameras it says where the joints
  will really be after each command: behind a command, stopped by something, or with the jaw held open by a thing.
- **Planner** (`planner.py`). One small network finds the thing to pick up in the wrist picture, another sees how far a held thing is from its place. The planner
  shifts the next five commands by up to 3 cm over the table and asks LeWM where the joints would really be. From these joints the arm's own geometry (the MuJoCo
  model of the Franka, with its wrist camera) says where the thing would then be in the picture. The planner keeps the shift that brings the thing between the
  fingers, or over its place. As long as neither would be so, the jaw is not shut, or not opened. Where a thing has to be between the fingers was measured, for
  each kind of thing, in LIBERO's demonstrations.

## Train

An episode is a folder; [fcpg_libero/data.py](fcpg_libero/data.py) says what is in it. The released arm can record more of them:

```bash
python exam.py libero --server /tmp/fcpg.sock --models models --out out/record --record data        # keeps what succeeded
python labels.py data --models models                                      # what the two small networks of the planner learn from
DINOV3=/path/to/dinov3 python extract.py data                              # pictures -> patches

python train_actor.py  --data data --settings models/actor.pt --out out/actor
python train_actor.py  --data data more --settings models/actor.pt --init out/actor/actor.pt --share more=0.15 \
    --after-mistakes more=0.7 --steps 12000 --lr 5e-5 --warmup 500 --out out/actor2        # a new kind of demonstration
python train_lewm.py   --data data more --settings models/lewm.pt --out out/lewm
python train_finder.py --data data --planner models/planner.json --out out/finder.pt
python train_place.py  --data data --places places.json --out out/place.pt
python train_in_view.py --data data --words models/words.json --out out/in_view.pt
```

How the released models were trained:

| | from | steps | |
| --- | --- | --- | --- |
| reader and Actor | random weights, 53,546 episodes | 100,000 of 256 moments | in one go; the last step is used, nothing was chosen on the way |
| | these weights, 19,400 of the same episodes and 3,181 with boxes in the way | 12,000 of 256 moments | the last step; 21 % of the moments come from the episodes with boxes, half of which begin with a hand that is stuck |
| LeWM | random weights, 12,000 of the usual episodes and 1,989 with boxes | 40,000 of 64 moments | in one go, the last step |
| finder | 12,622 episodes, 98,770 pictures | 8,000 of 128 pictures | |
| place | 51,320 pictures, 37,426 of them drawn by `labels.py` | 6,000 of 256 pictures | |
| in view | the first pictures of 9,600 episodes | 3,000 of 96 pictures | |

The 53,546 episodes were made in LIBERO's scenes by a program that knows where everything is. It repeats what once worked (successful runs of an earlier version,
which had learned from LIBERO's own 1,956 demonstrations), moved along with the things, looks whether that succeeded and tries again if not. Table, wall and floor, light, external camera, noise, the arm's first posture, the things' places and additional things were
changed at random, but only the pictures show it. Part of the episodes begin with a mistake of an earlier network that the program then repairs. In the 3,181
additional ones, solid boxes stand between the external camera and the things: the program goes round them, or backs off when the hand has got stuck.
**Nothing of LIBERO-plus or LIBERO-Occ was used**, no scene, no thing, no texture. But the demonstrations were chosen knowing what earlier versions had failed at
in these tests. This program and the episodes are not part of the release. The training programs here are cleaned versions of
the ones that trained the released models. Started from random weights on the same 1,288 episodes, old and new came out alike: after 1,500 steps the
Actor's next five commands were 2.21 and 2.19 usual steps off in episodes kept apart.

## Good to know

- An episode is not repeated bit by bit: how many questions are answered together changes the last digits of the answers. Of 120 episodes asked twice, 117 had
  success both times, one only the first and one only the second time.
- LIBERO-plus's noise is made for pictures of 256 x 256. Ours is added to the small picture with the same functions, see
  [plus_noise.py](fcpg_libero/plus_noise.py).
- The instruction is mapped to one of the 40 tasks. For an instruction that is neither one of them nor one of LIBERO-plus's there is no answer.
- When something solid stands in the way, the hand can still get stuck at it: 35 of the 159 failures in LIBERO-Occ's long tasks are of this kind.
- The finder can be led astray by a strange thing right beside its target. In LIBERO-Occ's milk task a black book stands next to the milk; when the hand is near,
  the finder points to the book. With the planner 24 of these 50 episodes succeed, with `--actor-only` all 50. The finder was not trained with strange things close
  to the target.
- On LIBERO's tasks the planner and LeWM add little to this Actor, which has seen 57,000 demonstrations; see
  [What each part is worth](../README.md#what-each-part-is-worth).

## Licences

The code and the models of this folder: MIT, as the rest of the repository. LIBERO and LIBERO-Occ are MIT; LIBERO-plus's repository names no licence, and
nothing of it is contained here. DINOv3 has its own [licence](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). LeWM:
[arXiv 2603.19312](https://arxiv.org/abs/2603.19312); SIGReg: [arXiv 2511.08544](https://arxiv.org/abs/2511.08544).
