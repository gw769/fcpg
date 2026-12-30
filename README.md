# FCPG on the SO-101 arm

FCPG (feedback-conditioned proprioceptive grounding) is a few-shot manipulation system for the low-cost SO-101 arm.
Pre-trained on public robot recordings, it learns a pick-and-place task from two demonstrations. It is designed for
camera occlusion: stored images are read out conditioned on the current proprioceptive state, so that observations
made before an occlusion remain usable during it.

In 100 simulated scenes with objects and containers unseen during training, the system succeeds in 91 trials, and in
91 with both cameras occluded. On the same scenes π0.5, fine-tuned on 400 demonstrations that include two of every
object, succeeds in 73 and 21 trials ([comparison with baselines](#comparison-with-baselines)).

**[Project page with videos](https://gw769.github.io/fcpg/)**

![Two simulated trials: external camera with a changing viewpoint; both cameras occluded](docs/demo.gif)

*Two simulated trials with objects and containers unseen during training. Left: the viewpoint of the external camera
changes about every 6 seconds, without notice to the system. Right: both cameras are occluded from the end of the
first action segment to the end of the trial. Insets: the images the system receives. Planning pauses are omitted.*

The system has four components:

- **FCPG reader.** It stores the last three images of each camera together with the joint positions at capture time
  and reads them out conditioned on the current joint positions, so that the policy retains visual information after a
  camera has lost its view.
- **Actor.** A Transformer policy that maps the output of the reader and the current proprioceptive state to an action
  sequence.
- **LeWM.** A world model built on LeWorldModel. From DINOv3-L patch features of the wrist and the external camera, an
  image memory of the last 30 images per camera, and a candidate action sequence, it predicts the resulting joint
  trajectory of the arm.
- **CEM planner.** The cross-entropy method samples action sequences around the proposal of the Actor and selects the
  one whose trajectory, as predicted by the LeWM, aligns the gripper best with the target object. It executes a grasp
  as one committed motion. While the wrist camera is occluded, the last observed object position in the wrist image is
  propagated by proprioception (forward kinematics) and serves as the target.

The external camera is uncalibrated and may be placed to the left of, to the right of or in front of the arm. An
end-effector projection network predicts, for every external image, the pixel at which the gripper would appear at a
queried position, and the planner servos the gripper towards the object in image space. A **robot service** executes
the actions on the arm.

Both the LeWM and the policy (reader and Actor) are trained in two stages: pre-training on public recordings
(*Archive* stage), then fine-tuning on two demonstrations of the task, picking up a red toy fish and placing it in a
box (*fish* stage; for the LeWM it also includes 0.5 s action segments recorded during autonomous rollouts). The
evaluation uses held-out data only: closed-loop trials in simulation, two public benchmarks, and open-loop prediction
on held-out recordings of the real arm with the images of one or both cameras removed for 0.5 to 16 seconds.

This repository contains one version of the system: the code, a simulator of our workspace, and a checkpoint that runs
in the simulator (see [Models](#models)). It is version 2026.12.2, which adds the [service for the real
arm](#robot-service) and a retrained [object localization network for the external
camera](#uncalibrated-external-camera) to version 2026.12.1. Most tables contain the results of version 2026.12.1,
from which the present version does not differ significantly in the simulator ([Version 2026.12.2](#version-2026122));
those of version 2026.12 are listed separately. Both can be reproduced with their releases
([2026.12.1](../../releases/tag/2026.12.1), [2026.12](../../releases/tag/2026.12)). The planner has been evaluated in
simulation only, not on the real arm; the object localization in the external camera has also been evaluated on
recorded images of the real arm. The same four components, trained for the Franka arm of the LIBERO benchmarks, are in
[`libero/`](libero), with [models of their own](../../releases/tag/2026.12-libero).

## Evaluation protocol

- **Frozen version, single evaluation.** Each version was frozen before any of its test scenes was inspected, and
  every scene was evaluated once per condition with the files of its release. Trials that ended with an execution
  error count as failures (version 2026.12: four, and one on the scenes 500 to 599; version 2026.12.1: eight).
- **Success criterion.** A trial is successful if the gripper has released the object, the arm has retreated upwards,
  and the object rests inside the container without finger contact. A trial ends as a failure after 32 action segments
  of 0.5 s.
- **Occlusion.** An occluded camera delivers a dark, nearly uniform image. The system is not notified and has to
  detect the occlusion from the image itself. The LeWM and the planner always use the actual images. Images stored
  before the occlusion remain in memory, except where the table states that the memory is cleared. The onset is either
  *early* (after the first action segment) or *late* (when the gripper is within 6 cm of the object), and the
  occlusion lasts to the end of the trial.
- **Occlusion duration.** From the onset to the release of the object, including the computation time of the planner:
  15 to 19 s in the median of the successful trials of version 2026.12, depending on the condition, and up to 47 s.
  Longer durations are evaluated under [Prolonged occlusion](#prolonged-occlusion).
- **Domain randomization.** Table and wall textures, the floor colour, and the positions, orientations and colours of
  the object, the container and a distractor are drawn at random in every scene; the illumination is not varied. The
  demonstrations show a red fish and a brown box on one table.
- **Statistics.** Paired comparisons on the same scenes use the two-sided exact McNemar test. For orientation: the 95
  % Wilson interval of 95 successes in 100 trials is 89 to 98 %.

## Results in simulation

Version 2026.12.1 differs from version 2026.12 in the planner, which executes a grasp as one committed motion. All
networks are unchanged. A new task still takes two demonstrations. The version was developed on the scenes 0 to 199
and 400 to 499, frozen, and then evaluated once on new scenes (500 to 599 in each group). The objects, containers,
tables and rooms of these scenes had not been used before. (An intermediate version had been evaluated once on the
scenes 400 to 499, with 87 successes in 100 trials with unseen objects against 76 of version 2026.12. The analysis of
its failures led to version 2026.12.1, so these scenes count as development scenes.)

| Condition | Fish and box | Unseen object and container |
|---|---|---|
| both cameras available | 100 / 100 | 94 / 100 |
| wrist camera occluded (early onset) | – | 91 / 100 |
| external camera occluded (early onset) | 97 / 100 | 95 / 100 |
| both cameras occluded (late onset) | 100 / 100 | 94 / 100 |
| both cameras occluded (early onset) | 98 / 100 | 94 / 100 |
| both cameras occluded, task interrupted by 60 s of random motion | 99 / 100 | 85 / 100 |
| both cameras occluded, task interrupted by 300 s of random motion | 97 / 100 | 88 / 100 |
| perturbed viewpoint of the external camera, system not notified | 97 / 100 | 98 / 100 |
| arbitrary viewpoint of the external camera: left, right or front | 98 / 100 | 90 / 100 |
| arbitrary viewpoint that changes about every 6 s during the trial | 95 / 100 | 95 / 100 |
| mirrored workspace: container on the right of the arm, external camera on the opposite side | 78 / 78 | 89 / 97 |
| object and container with colours different from the demonstrations | – | 87 / 100 |
| control: demonstrations of a different object and container | – | 3 / 100 |
| control: object invisible to both cameras | – | 0 / 100 |

The conditions are defined under [Evaluation protocol](#evaluation-protocol); the denominator of the mirrored
workspace is the number of scenes whose mirrored initial pose the arm can reach.

### Version 2026.12.2

Version 2026.12.2 uses the object localization network for the external camera that was fine-tuned on simulated and
real images ([Uncalibrated external camera](#uncalibrated-external-camera)). It also detects occlusions by the content
of the image, uses the axis of incomplete object masks, and plans for containers that are narrower than the object
([Robot service](#robot-service)). After all decisions had been made, this version and version 2026.12.1 were
evaluated once on the scenes 700 to 799 of each group, on which no version had been run before (occlusion with early
onset):

| System | Unseen, both cameras available | Unseen, both cameras occluded | Fish, both cameras available | Fish, both cameras occluded |
|---|---|---|---|---|
| version 2026.12.1 | 94 / 100 | 83 / 100 | 99 / 100 | 97 / 100 |
| **version 2026.12.2** | **94 / 100** | **87 / 100** | **99 / 100** | **97 / 100** |
| version 2026.12.2 w/o LeWM prediction | 95 / 100 | 80 / 100 | – | – |

- **Versions.** They do not differ significantly in any condition (smallest *p* = 0.22): the changes concern images of
  the real arm and situations that do not occur in these scenes. With unseen objects and both cameras occluded, version
  2026.12.1 succeeds less often on these scenes than on the scenes 500 to 599 (94 of 100) and on those of the
  [comparison with the baselines](#comparison-with-baselines) (91 of 100); over all 300 scenes it is 268 of 300 (89 %).
- **LeWM prediction.** Under occlusion, the prediction of the LeWM raises the number of successes from 80 to 87 of 100
  (10 scenes succeed only with the prediction, 3 only without it; *p* = 0.09). Together with the 200 scenes that were
  evaluated with version 2026.12.1, these are 272 successes with and 246 without the prediction in 300 scenes (36 scenes
  against 10; *p* < 0.001). With both cameras available there is no significant difference (279 and 284 of 300; *p* =
  0.40).

### Contribution of the changes

The scenes 500 to 599, evaluated with version 2026.12 and with the new grasp execution of version 2026.12.1:

| System | Unseen, both cameras available | Unseen, both cameras occluded | Fish, both cameras available | Fish, both cameras occluded |
|---|---|---|---|---|
| version 2026.12 | 76 / 100 | 73 / 100 | 100 / 100 | 94 / 100 |
| + committed grasp execution (version 2026.12.1) | 94 / 100 | 94 / 100 | 100 / 100 | 98 / 100 |
| version 2026.12.1 w/o LeWM prediction | 97 / 100 | 83 / 100 | 100 / 100 | 99 / 100 |

- **Generalization to unseen objects.** With both cameras available the success rate rises from 76 to 94 of 100 (23
  scenes succeed only with the new version, 5 only with the old one; *p* < 0.001), with both cameras occluded from 73
  to 94 (22 against 1; *p* < 0.001). With the fish there is no significant difference (100 and 100; under occlusion 94
  and 98).
- **LeWM prediction.** With both cameras occluded, the prediction of the LeWM raises the number of successes with
  unseen objects from 83 to 94 of 100 (*p* = 0.01). With both cameras available, there is no significant difference
  (94 with and 97 without the prediction; *p* = 0.51). Without the prediction, the planner assumes perfect tracking of
  all commands. The ablation was repeated on the 100 scenes with unseen objects of the [comparison with the
  baselines](#comparison-with-baselines): 91 successes with and 83 without the prediction under occlusion of both
  cameras (*p* = 0.08), 91 and 92 with both cameras available (*p* = 1.00). Over all 200 scenes the numbers are 185
  and 166 under occlusion (*p* = 0.001), 185 and 189 with both cameras available (*p* = 0.48). With the images
  rendered on the graphics card instead of by the software renderer, the scenes 500 to 599 yield 89 successes with and
  84 without the prediction under occlusion (*p* = 0.27), 97 and 95 with both cameras available (*p* = 0.73).
- **Object categories.** The scenes contain 13 object categories with 7 or 8 objects each. In the weakest category 6
  of 8 trials succeed with both cameras available and 6 of 8 with both cameras occluded (version 2026.12: 4 of 8 and 3
  of 7).

**Committed grasp execution.** In version 2026.12 the planner decided anew in every planning step whether to descend
and whether to close the gripper. On the development scenes this was the main cause of failures with unseen objects.
For such objects the gripper command of the Actor often lies between open and closed, and a closing that the planner
had already admitted was abandoned half-way 2.4 times per failed trial (0.4 times per successful trial). In addition,
the joint-space interpolation left the gripper 8.6 mm beside its goal (median) when it passed the top of the object,
so that a finger came down on the object in 23 of 68 descents. The planner now commits to a grasp:

1. *Placement.* The open gripper is placed with its fixed finger 8 mm beside the object, because only the other finger
   moves and would otherwise push the object over the clearance.
2. *Approach.* The gripper first moves horizontally and then descends vertically. The commands are corrected for the
   tracking lag that the LeWM predicts for them. On the same 68 descents this reduces the lateral deviation at the top
   of the object to 3.0 mm and the contacts to 10. If the object nevertheless stops the descent, the gripper is raised
   and the fixed finger is led down 12 mm further beside the object.
3. *Closing.* The gripper closes at most 8 mm above the table, also where the demonstrations closed higher: objects up
   to 32 mm high were lifted in 361 of 399 closings below 10 mm and in 4 of 29 closings above. An admitted closing is
   carried through until the object is held or the fingers have closed on nothing. The planner itself closes the
   gripper if the Actor hesitates above the object for two planning steps, and it opens a half-closed gripper that
   holds nothing. An object that keeps the fingers wider apart than in the demonstrations also counts as held.
4. *Release.* An object that was grasped lower than in the demonstrations is also released lower. The gripper then
   stays open and is withdrawn vertically by 80 mm.
5. *Search.* While no camera delivers an image, the planner cannot see that the closing fingers have pushed the object
   aside, and version 2026.12 repeated the grasp at the stored position until the time budget was exhausted. An object
   that fits between the open fingers in any orientation is now searched for after the second failed grasp: beside the
   stored position, first on the side of the arm's base and then on the other side.

Two corrections concern the localization of unseen objects. The wrist camera sees a tall object mostly from above, so
that the center of its mask lies at another height than in the external image; both heights are now taken from the
demonstrations. An object that has not been localized yet is also accepted at a detection score below the threshold if
both finders for the external image give the same position (within 8 of 224 pixels).

**Joint training on real and simulated data (not adopted).** The LeWM of versions 2026.12.1 and 2026.12.2 is that of
version 2026.12, trained on real recordings only. A second LeWM was trained from random initialization on the same
real data together with simulated rollouts (16 action sequences from each of 17,309 states near an object). It
predicts the outcome of simulated grasps better (area under the ROC curve 0.699 against 0.493; held-out object
categories 0.699 against 0.536), but equally well with the images of another state (0.704 and 0.686), so that the
prediction does not rest on the shape of the object. It is less accurate on real recordings (3.04 against 2.86 mm on
535 action segments of our arm; area under the ROC curve 0.893 against 0.968 for closing motions of other arms), and
in closed loop 176 of 200 trials succeed against 183 with the released LeWM (development scenes 400 to 499). Repeating
the last training stage with a higher learning rate did not help (3.85 mm).

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/unseen --categories unseen --indices 500 600 --modes full
MUJOCO_GL=egl python scripts/sim_exam_run.py out/unseen-both --categories unseen --indices 500 600 --modes full \
    --references out/unseen/references --occlude both
# grasp execution of version 2026.12: --stepwise-grasp; without LeWM prediction: --no-world-model
```

## Results of version 2026.12 in simulation

The following results were obtained with version 2026.12 and its models; `--stepwise-grasp` selects its grasp
execution.

### Object and container of the demonstrations

![Two trials in the same scene, one with an occluded wrist camera](docs/simulator-trial.jpg)

*Two trials in the same scene, from left to right: start, grasp, lift, transport, release. Large: external camera.
Inset: wrist camera.*

200 scenes on the table of the demonstrations: 100 with the fish, the box and a blue tube as distractor, 100 with one
to four additional distractor objects.

| System and condition | Success |
|---|---|
| full system, both cameras available | 199 / 200 |
| full system, wrist camera occluded (late onset, wrist image memory cleared) | 197 / 200 |
| same condition, object position kept fixed in the wrist image instead of propagated by proprioception | 74 / 200 |
| both cameras available, w/o LeWM prediction (perfect tracking of all commands assumed) | 196 / 200 |

With the wrist image memory cleared, the system retains only the external camera, proprioception and the propagated
object position. Propagation accounts for 123 of the 197 successes (*p* < 10⁻³⁵); the LeWM makes no significant
difference in this setting (*p* = 0.25). The simulated planner uses the exact pose of the wrist camera; on the real
arm this pose comes from a calibration.

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/nominal --categories nominal distractors --indices 20100 20200 \
    --modes full                                      # fourth row: also --no-world-model
MUJOCO_GL=egl python scripts/sim_exam_run.py out/nominal-wrist --categories nominal distractors --indices 20100 20200 \
    --modes full --wrist-failure-onset 60             # third row: also --no-propagation
```

100 domain-randomized scenes with the fish and the box:

| Condition | Success |
|---|---|
| both cameras available | 99 / 100 |
| wrist camera occluded (late onset, wrist image memory cleared) | 99 / 100 |
| external camera occluded (early onset) | 96 / 100 |
| both cameras occluded (late onset) | 97 / 100 |
| both cameras occluded (early onset) | 95 / 100 |
| perturbed viewpoint of the external camera, system not notified | 98 / 100 |
| same scenes, previous version: fixed camera pose assumed, one object localization network for both cameras | 71 / 100 |
| arbitrary viewpoint of the external camera: left, right or front | 92 / 100 |
| arbitrary viewpoint that changes about every 6 s during the trial | 97 / 100 |
| mirrored workspace: container on the right of the arm, external camera on the opposite side | 72 / 74 |
| mirrored workspace, both cameras occluded (late onset) | 71 / 74 |

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/randomized --categories randomized --indices 300 400 --modes full
MUJOCO_GL=egl python scripts/sim_exam_run.py out/randomized-wrist --categories randomized --indices 300 400 \
    --modes full --wrist-failure-onset 60
# occluded cameras: --occlude external or both; late onset: also --occlusion-onset 60
# perturbed viewpoint: --categories randomized_viewpoint; previous version: --fixed-camera-pose --shared-localization
# arbitrary viewpoint: --categories randomized_arbitrary_viewpoint; changing during the trial: also
# --viewpoint-interval 5 (the camera is displaced before the first image that is captured after 5 seconds)
# mirrored workspace: --categories randomized_mirrored
# (scenes whose mirrored start pose the arm cannot reach are excluded; the denominator gives the number of scenes)
```

### Uncalibrated external camera

The pose of the external camera is neither stored nor measured nor estimated, and the arm performs no calibration
motion. The planner works in image space, as in image-based visual servoing. The end-effector projection network
(`fcpg/v21_hand_forecast.py`) processes every external image separately; its inputs are the DINOv3-L patch features
and the link positions given by proprioception. For a queried gripper position it predicts the pixel at which the
gripper would appear in this image. The planner optimizes the gripper position until its predicted projection
coincides with the object, and determines the dimensions and the position of the container in the same way from its
corners. The network was trained on simulated images only (`scripts/make_camera_pictures.py`), with randomized camera
pose, table, room, illumination and arm colour, and with surface textures that do not occur in any test scene. No
training image was rendered from the camera pose of our robot: a network trained with such images memorized this
viewpoint and returned its projections even for images of other scenes.

Object appearance depends on the viewpoint. The external camera therefore has its own object localization network,
fine-tuned from the one for both cameras on simulated images from all directions (`scripts/make_finder_pictures.py`)
together with real images. The simulated images show the fish, the paper box, and objects and containers composed at
random from geometric primitives; the 13 object and six container categories of the test scenes are not among them. The
real images are the wrist images of the Archive recordings and the external images of demonstrations 0 and 1, both with
the masks of the object. The container is learned from the simulated images only: both demonstrations show it at the
same place, and a network trained with its real masks learned that place (container found in 447 of the 566 images
below, instead of 565).

Real images are necessary in this training. They were added after version 2026.12.1, whose network was fine-tuned on
simulated images only. On 566 external images of 60 grasps of the real arm, none of which was used for training:

| Network for the external camera | Detections on another object |
|---|---|
| the network for both cameras, without fine-tuning | 14 / 566 |
| fine-tuned on simulated images only (version 2026.12.1) | 75 / 543 |
| **fine-tuned on simulated and real images** | **1 / 534** |

The denominators are the images with a detection. In the simulator the two fine-tuned networks do not differ
significantly: in 900 paired trials (unseen objects and fish, with and without occlusion, arbitrary and changing
viewpoints), the system succeeds 857 times with the previous network and 855 times with the new one. The results in the
other tables were obtained with the previous network.

In both demonstrations of the fish stage the container is on the left of the arm. If it is on the right, the Actor
operates in the mirrored frame: joint positions, image patch grids, object features and target are mirrored, and its
output is mirrored back (`fcpg/mirrored_actor.py`). Half of its Archive training rows were augmented in the same way.
The LeWM and the planner operate in the original frame, and nothing changes when the container is on the left.

![Six external images from different viewpoints with predicted projections](docs/hand-forecast.jpg)

*Six images of test scenes, selected at random, each with a different camera pose, table, room and arm colour. Orange:
predicted projections of the gripper for table positions 7 cm apart. White rings: ground truth.*

Mean positioning error on the table that results from the predicted projection, over the part of the table that is
within reach and in view:

| Test images | End-effector projection network | Fixed camera pose assumed |
|---|---|---|
| camera pose of our robot (excluded from training) | 6.0 mm | 1 mm |
| perturbed viewpoint | 6.5 mm | 61 mm |
| arbitrary viewpoint | 8.1 mm | 192 mm |
| arbitrary viewpoint, unseen tables, rooms and arm colours | 9.0 mm | 192 mm |
| mirrored image and mirrored arm | 13.7 mm | |
| control: image of a different scene | 205 mm | |
| control: arm removed from the image | 21 mm | |

The last three rows test whether the network uses the image or reproduces memorized values. A mirrored image has to
yield mirrored projections (with a larger error, because the arm itself is not symmetric), and the image of a
different scene has to yield wrong ones. With the arm removed the error increases but the prediction does not fail,
since the table and the empty region at the position of the arm are still visible.

On real images the error is larger. On images of our robot the median error is 8.7 px (images of 224 x 224 px; 3.5 px on
simulated images), measured against camera poses for which the silhouette of the arm model coincides with the
segmented arm. On 2,724 images of 94 public SO-101 data sets it is 20 px, measured against poses registered in the same
way. A network trained additionally on 18,696 recorded images of 619 other public data sets reduces this error to 8 px,
but it is less accurate on our robot (11 px) and is not used.

### Unseen objects and containers

100 domain-randomized scenes, each with a different object and a different container: 13 object categories (cube,
block, cylinder, hexagonal prism, ball, cone, stone, L-shape, T-shape, mug, bottle, bar, disk) and six container
categories (box, tray, bowl, plate, basket, mat), each instance with its own size and colour. Every container is wide
enough for its object in any orientation. No network is trained on them. Before each trial the system receives two
demonstrations by a scripted expert with this object and this container on the table of the original demonstrations.
It extracts from them the appearance features and the dimensions of both, the grasp pose, and the approach and release
heights (`sim/demonstrations.py`). The object masks in the demonstration images are ground truth from the simulator;
for real demonstrations they would have to be annotated or produced by a segmentation model. In the test scene the
object and the container have the same appearance as in their demonstrations; everything else is randomized.

| Condition | Success |
|---|---|
| both cameras available | 82 / 100 |
| wrist camera occluded (early onset) | 77 / 100 |
| external camera occluded (early onset) | 78 / 100 |
| both cameras occluded (late onset) | 69 / 100 |
| both cameras occluded (early onset) | 74 / 100 |
| perturbed viewpoint of the external camera, system not notified | 79 / 100 |
| same scenes, previous version: fixed camera pose assumed, one object localization network for both cameras | 58 / 100 |
| arbitrary viewpoint of the external camera: left, right or front | 83 / 100 |
| arbitrary viewpoint that changes about every 6 s during the trial | 86 / 100 |
| mirrored workspace: container on the right of the arm, external camera on the opposite side | 82 / 97 |
| mirrored workspace, both cameras occluded (late onset) | 78 / 97 |
| object and container with colours different from the demonstrations | 74 / 100 |
| control: demonstrations of a different object and container | 1 / 100 |
| control: object invisible to both cameras | 0 / 100 |

In the single success of the first control, the demonstrations showed a bar and a plate and the scene contained a
bottle and a bowl, which are similar in shape: both objects are elongated, both containers are round.

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/unseen --categories unseen --indices 200 300 --modes full
MUJOCO_GL=egl python scripts/sim_exam_run.py out/unseen-both --categories unseen --indices 200 300 --modes full \
    --references out/unseen/references --occlude both   # or wrist, external; late onset: also --occlusion-onset 60
# perturbed viewpoint: --categories unseen_viewpoint (previous version: --fixed-camera-pose --shared-localization);
# arbitrary viewpoint: unseen_arbitrary_viewpoint (changing during the trial: also --viewpoint-interval 5);
# mirrored workspace: unseen_mirrored; other colours: unseen_color
# the two controls: --mismatched-demonstrations 1, --hidden-target
```

**Image input of the Actor.** The Actor receives images while it searches for the object. Once the wrist camera
detects the object, the Actor is conditioned only on the object mask features (position relative to the gripper, size,
orientation), proprioception and the target, and its image input is masked, as in 30 % of its training rows with the
fish in the wrist image (`fcpg/blank_pictures.py`). With unmasked images of objects, tables or rooms outside its
training distribution, it sometimes stopped above the object with an open gripper and never closed it. The same rule
applies to mask features remembered from before an occlusion of the wrist camera. The image input is also masked while
both cameras are occluded, and while the gripper holds an unseen object: the release was learned above the box of the
fish, and above other containers the policy could hold the object until the end of the trial.

**Planner under occlusion.** While the wrist camera is occluded, the planner uses the last observed object position,
propagated by proprioception (`fcpg/wrist_token_memory.py`). It does the same close to tall objects that no longer fit
into the field of view of the wrist camera. If the last observation showed the object only partially, or from more
than 6 cm away, the position measured in the external image is used instead, because it is more accurate at this
range. The planner also retains the last observed object orientation until the grasp; if neither camera has provided
an orientation for six planning steps near the object, the gripper closes as if the object lay across the fingers. If
the object slips out of the gripper above the container while both cameras are occluded, the system treats it as
released there, since no observation could reveal its position.

### Prolonged occlusion

In the conditions above the occlusion lasts as long as the task. To extend it, the task is interrupted after the first
action segment by 60 s or 300 s of random joint motion between configurations with the fingertips 17 to 28 cm above
the table, at up to 20 units per second and joint. The arm then returns to its last command before the interruption,
and the policy resumes the task. All paths keep the gripper clear of the objects (known from the simulator, not
available to the system). Both cameras are occluded from the end of the first action segment to the end of the trial.
In the control condition the same motion is executed with both cameras available. The scenes are those of the two
tables above; each was evaluated once per condition. The table lists the successful trials of 100; the duration is
that from the onset to the end of the trial.

| Interposed random motion | Occlusion duration, median (max.) | Fish and box: full system | Fish and box: w/o LeWM prediction | Unseen objects: full system | Unseen objects: w/o LeWM prediction |
|---|---|---|---|---|---|
| none (tables above) | 17–21 s (42 s) | 95 | 94 | 74 | 59 |
| 60 s | 94–98 s (123 s) | 90 | 92 | 76 | 61 |
| 300 s | 335–339 s (366 s) | 90 | 92 | 72 | 61 |
| 300 s, both cameras available (control) | 0 s | 98 | – | 83 | – |

![Left: success rate against the occlusion duration. Right: prediction error of the LeWM against the time since the onset](docs/prolonged-occlusion.svg)

*Left: success rate against the occlusion duration with 95 % Wilson intervals; the first point is the task with both
cameras available, the second one the occlusion of the uninterrupted task. Right: mean error of the predicted gripper
position during the 300 s of random motion.*

- **Duration.** After an occlusion of 335 to 339 s in the median (maximum 366 s) the system succeeds in 90 of 100
  scenes with the fish and in 72 of 100 with unseen objects, against 95 and 74 in the uninterrupted task (*p* = 0.06
  and 0.82). With the fish the same scenes succeed after 60 s and after 300 s of motion; with unseen objects there is
  no significant difference (76 and 72, *p* = 0.34).
- **Stored object position.** The stored object position does not degrade: its median error with respect to the
  simulator is 6.2 mm (fish) and 7.9 mm (unseen objects) after 300 s of motion, the same as in the uninterrupted task.
- **LeWM prediction.** The gripper position predicted by the LeWM for 0.5 s ahead deviates from the measured one by
  3.6 mm on average between 10 and 30 s of the random motion and by 3.7 mm between 240 and 300 s (11.1 mm in both
  periods if perfect tracking is assumed). The error does not grow with time, because every prediction starts from the
  measured joint positions. During the same motion with both cameras available it is slightly larger (4.4 mm between
  240 and 300 s).
- **Ablation.** With unseen objects the full system succeeds more often than without the LeWM prediction: 76 against
  61 at 60 s (*p* = 0.003) and 72 against 61 at 300 s (*p* = 0.06). With the fish there is no significant difference
  (90 against 92 at both durations, *p* = 0.73).
- **Control with both cameras available.** With both cameras available during and after the 300 s of motion the system
  succeeds in 98 and 83 of 100 scenes, against 99 and 82 in the uninterrupted task with both cameras available (*p* =
  1.00 and 1.00). The interruption alone therefore does not lower the success rate. Compared with this condition, 8
  fewer scenes with the fish and 11 fewer with unseen objects succeed under occlusion (*p* = 0.04 and 0.052; the
  latter is not significant).
- **Failures after the interruption.** The five scenes with the fish that succeed only without the interruption are
  the same at 60 s and at 300 s. All five succeed in the control condition, so these failures originate in the
  interruption under occlusion and not in its duration. The first action segment after it starts from rest, and its
  realized alignment deviates from the predicted one by 8.2 mm (60 s) and 8.5 mm (300 s) in the median, against 6.1 mm
  in the same segment of the uninterrupted task; two segments later there is no such difference (4.3, 4.5 and 5.5 mm).
  In four of the five scenes a finger comes down on the fish within the first two segments after the interruption. The
  contact blocks the descent or displaces the fish, which cannot be observed while both cameras are occluded.
- **Limitations.** The object and the container are static during the occlusion; a displacement caused from outside
  could not be observed. The random motion displaced no object: the fish did not move, and unseen objects moved by at
  most 5.4 mm in 300 s, by slow sliding of the simulated object at rest. 2 of the 1000 trials ended with an execution
  error and count as failures. Five trials of the control condition were restarted because the GPU had run out of
  memory.

```bash
MUJOCO_GL=egl python scripts/sim_exam_run.py out/prolonged --categories unseen --indices 200 300 --modes full \
    --references out/unseen/references --occlude both --random-motion 300     # fish and box: --categories randomized --indices 300 400
# without LeWM prediction: also --no-world-model; control: without --occlude
```

### Comparison with baselines

Five policies that are commonly used on this arm, evaluated on the same scenes. These are the test scenes of version
2026.12. Some of the failures of that version on them had been analysed before the new grasp execution was developed.
Version 2026.12.1 was developed on other scenes and evaluated on these once, after its freeze.

| Condition | FCPG, version 2026.12.1 | FCPG, version 2026.12 | π0.5 | SmolVLA | ACT | ACT, occlusion augmentation | Diffusion Policy |
|---|---|---|---|---|---|---|---|
| *fish and box* | | | | | | | |
| table of the demonstrations | 98 / 100 | 99 / 100 | 91 / 100 | 52 / 100 | 53 / 100 | 46 / 100 | 70 / 100 |
| domain randomization | 100 / 100 | 99 / 100 | 80 / 100 | 28 / 100 | 45 / 100 | 34 / 100 | 25 / 100 |
| wrist camera occluded (late onset) | 99 / 100 | 99 / 100 | 78 / 100 | 28 / 100 | 26 / 100 | 34 / 100 | 22 / 100 |
| external camera occluded (early onset) | 100 / 100 | 96 / 100 | 57 / 100 | 11 / 100 | 0 / 100 | 29 / 100 | 7 / 100 |
| both cameras occluded (late onset) | 95 / 100 | 97 / 100 | 26 / 100 | 25 / 100 | 0 / 100 | 29 / 100 | 8 / 100 |
| both cameras occluded (early onset) | 94 / 100 | 95 / 100 | 5 / 100 | 7 / 100 | 0 / 100 | 29 / 100 | 3 / 100 |
| perturbed external viewpoint | 99 / 100 | 98 / 100 | 63 / 100 | 19 / 100 | 35 / 100 | 29 / 100 | 21 / 100 |
| arbitrary external viewpoint | 96 / 100 | 92 / 100 | 28 / 100 | 3 / 100 | 11 / 100 | 4 / 100 | 2 / 100 |
| external viewpoint changing during the trial | 99 / 100 | 97 / 100 | 34 / 100 | 4 / 100 | 9 / 100 | 3 / 100 | 2 / 100 |
| mirrored workspace | 73 / 74 | 72 / 74 | 25 / 74 | 0 / 74 | 0 / 74 | 0 / 74 | 0 / 74 |
| *unseen object and container* | | | | | | | |
| both cameras available | 91 / 100 | 82 / 100 | 73 / 100 | 20 / 100 | 26 / 100 | 21 / 100 | 12 / 100 |
| wrist camera occluded (early onset) | 90 / 100 | 77 / 100 | 67 / 100 | 20 / 100 | 4 / 100 | 22 / 100 | 4 / 100 |
| external camera occluded (early onset) | 93 / 100 | 78 / 100 | 38 / 100 | 11 / 100 | 0 / 100 | 15 / 100 | 1 / 100 |
| both cameras occluded (late onset) | 89 / 100 | 69 / 100 | 30 / 100 | 15 / 100 | 0 / 100 | 20 / 100 | 2 / 100 |
| both cameras occluded (early onset) | 91 / 100 | 74 / 100 | 21 / 100 | 8 / 100 | 0 / 100 | 19 / 100 | 2 / 100 |
| perturbed external viewpoint | 96 / 100 | 79 / 100 | 55 / 100 | 9 / 100 | 17 / 100 | 14 / 100 | 14 / 100 |
| arbitrary external viewpoint | 93 / 100 | 83 / 100 | 27 / 100 | 6 / 100 | 3 / 100 | 2 / 100 | 3 / 100 |
| external viewpoint changing during the trial | 93 / 100 | 86 / 100 | 23 / 100 | 4 / 100 | 4 / 100 | 1 / 100 | 1 / 100 |
| mirrored workspace | 90 / 97 | 82 / 97 | 13 / 97 | 0 / 97 | 0 / 97 | 0 / 97 | 1 / 97 |
| colours different from the demonstrations | 86 / 100 | 74 / 100 | 84 / 100 | 23 / 100 | 21 / 100 | 26 / 100 | 16 / 100 |

The training data differ between FCPG and the baselines:

- **Baselines.** 400 demonstrations by a scripted expert in the same simulator: 200 with the fish (50 each on the
  table of the demonstrations, with domain randomization, with a perturbed and with an arbitrary external viewpoint),
  and two with each of the 100 object-container pairs in the lower half of the table, which are therefore part of the
  training data of the baselines. All policies were trained with the LeRobot implementations (π0.5 with 32-bit weights
  and with normalization statistics over all frames, as in the original code): π0.5: fine-tuned from
  `lerobot/pi05_base`, 8,000 steps, batch size 32; SmolVLA: fine-tuned from `lerobot/smolvla_base`, 20,000 steps,
  batch size 64; ACT: 80,000 steps, batch size 32; ACT, occlusion augmentation: the same, with one or both cameras
  occluded in half of the training samples; Diffusion Policy: 60,000 steps, batch size 64. The number of actions
  executed before re-planning was selected for each policy on 48 separate validation scenes. Inference time is not
  counted for the baselines. A trial of a baseline is successful if the object rests in the container for one second
  without finger contact within 60 s of robot time; retreating is not required.
- **FCPG.** See [Models](#models): two demonstrations with the fish on the real arm (their trajectories transformed
  geometrically to other object and container positions), public recordings (1.48 million training rows), autonomous
  rollouts of the robot for the LeWM, and the kinematic model of the arm. Two smaller networks were trained on
  simulated images without actions: 24,372 images for object localization in the external camera and 293,800 images
  for the end-effector projection. The same two demonstrations of every other object are given to FCPG as a reference,
  but not used for training.
- **Sanity checks.** Replaying the actions of seven demonstrations in the evaluation program succeeded in all seven
  cases. In 24 scenes of its own training demonstrations ACT succeeds in 22. No method has demonstrations in the
  mirrored workspace.

## Results on public benchmarks

The same four components were trained for the Franka arm of LIBERO. These are the results of the third version; each
version was frozen before its evaluation, and every episode was evaluated once.

### LIBERO-Occ: external view occlusion

[LIBERO-Occ](https://github.com/litsh/Libero-Occ) places an occluder (cabinet, shelf, microwave or pot) between the
external camera and the target object in each of the 40 LIBERO tasks; the wrist camera is not occluded. All 2,000
initial states:

| Success rate (%) | FCPG | episodes | [GeoAlign-WAM](https://arxiv.org/abs/2612.16256) | [AWAM](https://arxiv.org/abs/2610.23396) | [VIM](https://arxiv.org/abs/2606.10862), with wrist view |
|---|---|---|---|---|---|
| Spatial | **98.2** | 491 / 500 | 84.3 | 84.6 | 83 |
| Goal | **97.4** | 487 / 500 | 85.2 | 84.8 | 81 |
| Object | **94.2** | 471 / 500 | 79.3 | 93.2 | 92 |
| Long | 68.2 | 341 / 500 | **83.7** | 41.0 | 40 |
| **Average** | **89.5** | 1790 / 2000 | 83.1 | 75.9 | 74.0 |

Bold: highest of the four methods. The values of the other methods are taken from the linked papers, and the
experimental conditions differ. GeoAlign-WAM was trained on the original LIBERO demonstrations, FCPG on about 57,000
synthetic demonstrations. In 3,181 of these, obstacles stand between the external camera and the objects; they were
added because the first version had failed in this benchmark by colliding with the occluder. They contain no scene and
no object of LIBERO-Occ. GeoAlign-WAM additionally receives point maps in the robot frame and AWAM the depth of the
initial images. VIM is listed with the real wrist view, since the other three methods also use both cameras; from the
external view alone it reaches 65.1 %.

Of the 159 failures on the Long suite, the end effector remained stationary for five seconds or more in 35. The
[ablation](#ablation-study) shows how much the individual components contribute.

### LIBERO-plus: robustness to perturbations

[LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) evaluates the 40 LIBERO tasks in 10,030 variants with seven
categories of perturbation.

| Success rate (%) | FCPG | episodes | [InteractVLA](https://arxiv.org/abs/2611.22584), with LLM agent | [Awomo-0.5I](https://arxiv.org/abs/2612.11741) | [AG-WAM](https://arxiv.org/abs/2611.32722) | [CogACT2](https://arxiv.org/abs/2611.37948) | π0.5 ([reported here](https://arxiv.org/abs/2603.22078)) |
|---|---|---|---|---|---|---|---|
| Camera viewpoints | 98.7 | 1578 / 1599 | **99.5** | 98.6 | 98.4 | 91.1 | 75.4 |
| Robot initial states | 97.0 | 1504 / 1550 | **98.9** | 89.9 | 94.5 | 93.0 | 77.5 |
| Language instructions | 94.8 | 1457 / 1537 | **99.9** | 94.3 | 90.1 | 95.5 | 85.6 |
| Light conditions | 98.0 | 1119 / 1142 | **100.0** | 99.5 | 98.1 | 99.6 | 96.9 |
| Background textures | 97.0 | 1044 / 1076 | **100.0** | 98.8 | 99.0 | 99.4 | 94.6 |
| Sensor noise | 97.3 | 1557 / 1601 | 98.4 | **99.1** | 98.4 | 95.9 | 89.7 |
| Objects layout | 91.5 | 1395 / 1525 | **99.2** | 91.0 | 88.9 | 90.2 | 85.7 |
| **Total** | 96.3 | 9654 / 10030 | **99.4** | 95.9 | 95.1 | 94.6 | 85.7 |

Bold: highest of the six methods. The total of Awomo-0.5I is the mean over the seven categories; the values of CogACT2
are means over five runs. InteractVLA has the highest total known to us: a large language model controls a policy at
test time, after practice in similar scenes (98.3 % without practice). [Kairos 3.2](https://arxiv.org/abs/2612.00978)
reaches 96.5 % with such an agent and 92.9 % without. Among the remaining methods, the highest total known to us after
Awomo-0.5I is that of [4DTac](https://arxiv.org/abs/2612.36281), 95.5 %. On the original LIBERO benchmark FCPG reaches
98.2 % (1963 of 2000 episodes).

### All versions

| Success rate (%) | LIBERO-Occ | LIBERO-Occ, Long | LIBERO-plus | LIBERO | Training data and changes |
|---|---|---|---|---|---|
| first | 88.8 | 61.6 | 94.3 | 97.2 | the original LIBERO demonstrations (1,956) and about 70,000 synthetic ones |
| second | 85.0 | 59.2 | 96.2 | 97.7 | 53,546 synthetic demonstrations only, now including objects far from the arm; the language instruction is interpreted together with the first image; all large networks trained again from random initialization |
| third | 89.5 | 68.2 | 96.3 | 98.2 | additional training on 3,181 demonstrations with obstacles; the planner predicts the object position in the wrist image by forward kinematics instead of a linear approximation |

The third version does not differ significantly from the second on LIBERO-plus (*p* = 0.70), nor from the first on
LIBERO-Occ in total (*p* = 0.39). It is significantly better than the first on LIBERO-plus (*p* < 10⁻¹³) and on the
Long suite of LIBERO-Occ (*p* = 0.01), and better than the second on LIBERO-Occ (*p* < 10⁻⁸). Most variants of
LIBERO-plus (6,955 of 10,030) share a single initial state per task, so that one failing arrangement counts dozens of
times. On 640 new arrangements of our own without perturbation the three versions succeeded in 631, 627 and 626.

The changes were motivated by the failures of the previous version, in these benchmarks and in our own validation
scenes. Whether a change was effective was decided on validation scenes only: with obstacles 476 instead of 430
successes in 560 scenes, without obstacles 618 instead of 605 in 634 (second to third version).

### Differences in experimental conditions

- **Number of demonstrations.** The reader and the Actor were trained on 53,546 synthetic demonstrations of the 40
  tasks, about 27 times the number of original ones, with randomized tables, illumination, camera poses, initial
  states and layouts, followed by a short training phase that includes the 3,181 demonstrations with obstacles. The
  scripted expert replays the trajectories of successful rollouts of our earlier versions, which had been trained on
  the original LIBERO demonstrations (1,956 episodes). Awomo-0.5I and AG-WAM were trained on the augmented
  demonstrations of LIBERO-plus, Awomo-0.5I also on additional demonstrations by its authors; CogACT2 used only the
  original demonstrations of these tasks, after pre-training on very large open datasets.
- **No benchmark data in training.** No data, textures or settings of LIBERO-plus or LIBERO-Occ were used. The
  synthetic demonstrations were, however, designed to address failures of earlier versions in these benchmarks.
- **Privileged expert.** The scripted expert has access to the ground-truth object poses of the simulator. During
  evaluation the system receives only the images of the two cameras, the joint positions and the language instruction.
- **Closed task set.** A text model and a small network that also sees the first image map every instruction to one of
  the 40 training instructions. The mapping is correct for 97.7 % of the variants with a modified instruction; given
  the correct instruction, 96.7 % of the episodes succeed. Tasks outside this set are not supported.
- **Planner.** It uses the kinematic model of the arm, the mounting pose of the wrist camera, and the goal tolerances
  of the LIBERO scene files.
- **Sensor noise.** The noise model of LIBERO-plus is applied to images of 320 x 240 instead of 256 x 256 pixels.
- **Interruption.** The LIBERO-plus evaluation of the first version was interrupted once by a lack of main memory.
  Unfinished episodes were restarted from the beginning; no finished episode was repeated.

The code is in [`libero/`](libero) with a separate README: policy server, evaluation programs and the five training
programs. The models are in [a separate release](../../releases/tag/2026.12-libero).

## Ablation study

All results of this section were obtained with version 2026.12; the ablation of the LeWM in the later versions is
listed under [Contribution of the changes](#contribution-of-the-changes). The scenes of the preceding section were
evaluated again with components removed. *W/o LeWM prediction*: the planner assumes perfect tracking of all commands
instead of using the trajectory predicted by the LeWM. *Actor only*: neither LeWM nor CEM planner. Ten trials that had
been aborted by exhausted GPU memory were repeated.

| Test set | Full system | W/o LeWM prediction | Actor only |
|---|---|---|---|
| *SO-101, two demonstrations* | | | |
| fish, table of the demonstrations, no additional distractors | 100 / 100 | 99 / 100 | 0 / 100 |
| fish, domain randomization, both cameras available | 99 / 100 | 99 / 100 | 2 / 100 |
| fish, domain randomization, external camera occluded | 96 / 100 | 96 / 100 | 0 / 100 |
| fish, domain randomization, both cameras occluded | 95 / 100 | 94 / 100 | 0 / 100 |
| unseen object and container, both cameras available | 82 / 100 | 79 / 100 | 7 / 100 |
| unseen object and container, external camera occluded | 78 / 100 | 73 / 100 | 5 / 100 |
| unseen object and container, both cameras occluded | 74 / 100 | 59 / 100 | 0 / 100 |
| 100 further unseen objects and containers, both cameras occluded | 78 / 100 | 65 / 100 |  |
| *LIBERO, about 57,000 demonstrations* | | | |
| validation scenes | 618 / 634 | 615 / 634 | 615 / 634 |
| validation scenes with obstacles | 476 / 560 | 472 / 560 | 462 / 560 |
| LIBERO-Occ | 1,790 / 2,000 | 1,783 / 2,000 | 1,776 / 2,000 |

- **LeWM and CEM compensate for the small number of demonstrations.** After two demonstrations the Actor alone
  reproduces the course of the task but not the required positioning accuracy: it succeeds in 2 of 200 scenes with the
  fish, the full system in 199. After 57,000 demonstrations the Actor alone reaches nearly the same totals, and none
  of the differences in the LIBERO rows is significant (*p* ≥ 0.13).
- **The LeWM prediction is effective when visual feedback is missing and the object is unseen.** With both cameras
  occluded from the early onset, 74 of 100 trials with unseen objects succeed, without the prediction 59 (*p* =
  0.003). Because several test sets had been inspected, this comparison was repeated on 100 further, previously unused
  objects with the hypothesis fixed in advance: 78 against 65 (16 scenes succeed only with, 3 only without the
  prediction; *p* = 0.004). The difference arises mainly at release: assuming perfect tracking, the planner opens the
  gripper before the arm has arrived. In these 200 trials the object was released beside the container 20 times, with
  the prediction 3 times.
- **A linear response model does not replace the LeWM.** With a per-joint gain and offset, fitted on the simulated arm
  itself, 131 of these 200 trials succeed, against 152 with the LeWM (*p* < 0.001) and 124 under the perfect-tracking
  assumption. With at least one camera available, and with the fish, no difference is significant.
- **LIBERO-Occ by suite** (exploratory analysis). On the Long suite the full system succeeds in 341 of 500 episodes,
  the Actor alone in 307 (*p* = 0.004). On the Object suite the order is reversed, 471 against 499 (*p* < 10⁻⁷),
  almost entirely because of the milk task: a black book stands next to the milk, and at close range the object
  localization network responds to the book. The full system succeeds there in 24 of 50 episodes, the Actor alone in
  all 50.

## Open-loop prediction on the real arm

The system with the CEM planner of versions 2026.12.1 and 2026.12.2 has not been run on the real arm, so no grasp
success rates on hardware are available. The LeWM was evaluated on recordings of the arm: 535 action segments of 0.5 s
from six autonomous sessions, recorded on a later day than all training data and partly with a blue tube instead of
the fish. The LeWM receives the joint positions, the five commands and the image memory as recorded, and predicts the
joint trajectory of the segment. An occlusion is simulated by removing from the memory the images of the last 0.5 to
16 seconds; older images remain. In four of the sessions only the wrist camera was recorded, so that 132 segments (two
sessions) have images of both cameras. The recordings had been used before to select between versions of the LeWM;
they are unseen by the model, but not by us.

Mean error of the predicted gripper position:

| Predictor | 132 segments with both cameras | all 535 segments |
|---|---|---|
| LeWM | 2.77 mm | 2.86 mm |
| LeWM without images | 3.16 mm | 2.69 mm |
| linear regression on commands, joint positions and the last 0.5 s | 4.43 mm | 3.30 mm |
| per-joint gain and offset, fitted separately for the two servo settings | 4.58 mm | 3.81 mm |
| per-joint gain and offset | 7.56 mm | 6.06 mm |
| perfect tracking (every command is reached) | 14.32 mm | 12.12 mm |
| static (the arm does not move) | 18.06 mm | 16.03 mm |

The regression baselines were fitted on the rollout segments that the LeWM was trained on. The advantage of the LeWM
over linear regression is 1.65 mm on the 132 segments (95 % confidence interval 0.68 to 2.55 mm, bootstrap over
sessions, of which this subset has only two) and 0.45 mm on all 535 segments (-0.02 to 1.30 mm, not significant).
Images reduce the error on the 132 segments (by 0.39 mm, 0.10 to 0.66 mm), but not on all 535 (-0.17 mm, -0.58 to 0.31
mm).

| Images removed | 0.5 s | 1 s | 2 s | 4 s | 8 s | 16 s |
|---|---|---|---|---|---|---|
| *132 segments* | | | | | | |
| wrist camera | 2.71 mm | 2.71 mm | 2.70 mm | 2.67 mm | 2.65 mm | 2.63 mm |
| external camera | 2.97 mm | 2.97 mm | 2.98 mm | 3.08 mm | 3.27 mm | 3.58 mm |
| both cameras | 2.94 mm | 2.94 mm | 2.94 mm | 3.05 mm | 3.07 mm | 3.24 mm |
| segments with older images left in the memory | 125 | 125 | 125 | 118 | 93 | 52 |
| *all 535 segments* | | | | | | |
| wrist camera | 2.81 mm | 2.81 mm | 2.81 mm | 2.78 mm | 2.72 mm | 2.67 mm |
| external camera | 2.90 mm | 2.90 mm | 2.91 mm | 2.93 mm | 2.98 mm | 3.06 mm |
| both cameras | 2.87 mm | 2.87 mm | 2.87 mm | 2.87 mm | 2.83 mm | 2.82 mm |

The recordings are too short for longer occlusions: with the last 16 s removed, only 52 of the 132 segments retain an
older image. The mean joint error of the LeWM lies between 0.29 and 0.32 units in all conditions of the 132 segments
(range of an arm joint: -100 to 100, gripper: 0 to 100). On the held-out demonstration (demo 3) it is 0.30 units over
the first 0.5 s and 0.49 units over 4 s.

```bash
# action segments of autonomous rollouts: joint error (units) and gripper position error (mm), with and without images
python scripts/exam_v21_lewm_robot.py --exam EXAM.pt --memory EXAM-MEMORY.pt --arm-p ARM-P.json \
    --output OUT.json --lewm NAME=CHECKPOINT
# demo 3: joint error over the first 5 steps (0.5 s) and all 40 steps (4 s)
V21_ENCODER=dinov3_vitl16 python scripts/eval_v21_lewm_demo3.py RUN OUTPUT.json NAME=CHECKPOINT
```

## Setup

Python 3.10 and CUDA 12.1; `requirements.txt` lists the versions with which the released models were trained and
served.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -m pytest tests/
```

The models use DINOv3-L features: set `V21_ENCODER=dinov3_vitl16` (the simulator sets it itself). Training, open-loop
evaluation and the robot service also need the data and files listed under [Not included](#not-included).

## Models

Put the files of [release 2026.12](../../releases/tag/2026.12) into `models/` in this repository, or into any folder
given by the environment variable `FCPG_MODELS`, and replace `external-finder.pt` by the file attached to [release
2026.12.2](../../releases/tag/2026.12.2):

| File | Content |
|---|---|
| `checkpoint/` | FCPG reader, Actor and LeWM (17 million parameters) |
| `object-finder.pt` | object localization network: localizes the fish and the box in both images (2 million parameters) |
| `external-finder.pt` | the same for the external camera, fine-tuned on simulated images from all directions and on real images |
| `object-finder-references.npz` | reference features and dimensions of the simulated fish and box, from two scripted demonstrations in the simulator; for a real arm they are computed from its own demonstrations, see [Robot service](#robot-service) |
| `hold-reference.npz` | pose of the fish in the closed gripper, from the two demonstrations on the real arm |
| `hand-forecast.pt` | end-effector projection network: predicts the pixel of the gripper in an external image for a queried position (17 million parameters) |
| `arm-and-table.json` | conversion of the joint readings to angles, and the height of the table; no camera parameters |
| `wrist-calibration.json` | position of the fingertips in the wrist image |

The DINOv3-L weights are distributed by Meta under their own license. Download `model.safetensors` of
[timm/vit_large_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) (1.2 GB) and
save it as `dinov3-vitl16.safetensors` in the same folder.

A single trial in the simulator verifies the installation:

```bash
MUJOCO_GL=egl python scripts/sim_trial.py out/trial --device cuda:0        # or --device cpu, some minutes
```

It prints one line per action segment, ends with `released_over_box, fish in box True`, and stores the images the
system received in `out/trial/`.

The models of the LIBERO version are in [a separate release](../../releases/tag/2026.12-libero); their files are
described in [libero/README.md](libero/README.md).

## Simulator

`sim/` is a MuJoCo model of our workspace that executes the robot code of this repository in closed loop: the SO-101
with our fingers, the servo response and both cameras fitted to the real robot, the fish and the box. The test scenes
are organized in eighteen groups:

| Group | Scenes |
|---|---|
| `nominal` | no perturbation |
| `viewpoint`, `initial_state`, `instruction`, `illumination`, `background`, `image_noise`, `distractors`, `color` | one perturbation each |
| `randomized` | domain randomization of background, positions and colours |
| `unseen` | the same with an unseen object and container |
| `randomized_viewpoint`, `unseen_viewpoint` | perturbed external viewpoint |
| `randomized_arbitrary_viewpoint`, `unseen_arbitrary_viewpoint` | arbitrary external viewpoint |
| `randomized_mirrored`, `unseen_mirrored` | mirrored workspace |
| `unseen_color` | object and container in colours that differ from their demonstrations |

```bash
MUJOCO_GL=egl python scripts/sim_check_teacher.py out/teacher   # the scripted expert; needs no weights
MUJOCO_GL=egl python scripts/sim_exam_sheet.py out/items.png    # one pair of images per group
```

Closed-loop evaluation needs the files under [Models](#models): `scripts/sim_trial.py` runs single trials,
`scripts/sim_exam_run.py` many scenes, and `scripts/sim_exam_summary.py` compares the full system with the Actor
alone. The result files use shorter group names from earlier versions, which the command line accepts as well
(`sim/names.py`). Simulated time is accounted for, not measured: every computation takes the time it took on our
machine, independent of the speed of the host. Single trials can still differ between machines because of
floating-point rounding and of the OpenGL renderer. Unless stated otherwise, the SO-101 results in this README,
including those of the baselines, were rendered with the software renderer of Mesa
(`__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`). With rendering on the graphics card,
the default of the commands above, version 2026.12.1 succeeds in 97 of the 100 scenes with unseen objects (500 to 599)
with both cameras available and in 89 with both cameras occluded, instead of 94 and 94.

## Robot service

`scripts/serve_so101_v21_research.py` runs the system on the arm, as an HTTP service with a dashboard on the local
machine. The option `--released-system control` selects the configuration of the simulator (`fcpg/released_system.py`):
the checkpoint of the release with its target input, the same object localization, CEM planner and table check. With
`--released-system shadow` the plan is computed and recorded, and the Actor alone moves the arm. `--alignment-dynamics
commands` removes the prediction of the LeWM, as in the ablation above.

**This configuration has not been run on the real arm.** It was tested with the simulated arm in place of the hardware
(`sim/service.py`): trials are started as from the dashboard, and the arm returns to its initial pose in between. On
the scenes 500 to 549, 50 of 50 trials with the fish and 47 of 50 with unseen objects succeed; the evaluation program
of the simulator succeeds in 49 and 47 of the same scenes.

Three files describe the arm and the task:

- `arm-and-table.json` in the model folder: the joint calibration of the arm, the height of the table, and optionally
  the offsets of the joint zero positions (`joint_zero_offsets_deg`). After the usual manual calibration, the zero
  positions of the joints can differ from those of the arm model; an offset of a few degrees displaces the computed
  position of the gripper by centimetres. For our arm the offsets are 0, 0, -8.1, -4.5 and 5.8 degrees (rotation,
  lift, elbow, wrist flex, wrist roll). The released file contains the joint calibration of our arm without the
  offsets, since the simulated arm has none.
- `--alignment-response`: the geometry of the wrist camera on the gripper. For our arm it was determined together with
  the offsets from earlier recordings, without a calibration motion.
- `--finder-references`: appearance and dimensions of the object and the container, measured on two demonstrations
  recorded with the same arm. No network is trained. This step is necessary. In 275 wrist images from 55 earlier grasps
  of the real fish (gripper open, fingertips within 60 mm of the grasp position), the fish is localized 79 times with
  the reference file of the simulated fish, and 275 times with that of the two real demonstrations.

```bash
export V21_ENCODER=dinov3_vitl16 V21_DINOV2=off CUDA_VISIBLE_DEVICES=1
python scripts/measure_demonstrations.py references.npz --wrist CACHE --external CACHE --episodes 0 1 \
    --masks object-wrist.npz object-external.npz container-wrist.npz container-external.npz \
    --alignment-response wrist-camera.json --container-mm LENGTH WIDTH WALL_HEIGHT
python scripts/serve_so101_v21_research.py --released-system control --model-output models/checkpoint \
    --alignment-response wrist-camera.json --finder-references references.npz --output out/session \
    --enable-hardware --robot-port /dev/serial/by-id/... --wrist-device /dev/v4l/by-id/... \
    --external-device /dev/v4l/by-id/...
```

The system detects an occlusion in the image itself (`fcpg/v21_lens_cover.py`), independent of the brightness of the
occluder, by two criteria. An occluder on the lens is out of focus, and its image has no sharp edge: of 10,495 images
recorded on the real arm without occlusion, this criterion rejects one, an overexposed image without content. An
occluder at a distance from the lens is in focus and is recognized by its content: an image whose mean patch feature
has a cosine similarity below 0.7 to every stored image of the same camera is treated as missing. In 91 recorded trials
of the real arm (2,516 images per camera) this criterion rejects no external image and three wrist images: the
overexposed image, one in which the wall of the box hides gripper and object, and one at 0.695. In the simulator, a
folded, printed sheet in front of both cameras was tested on 100 scenes with unseen objects: 95 trials succeed with
late onset and 87 with early onset, against 77 and 74 without the second criterion. An occluder that hides only a part
of the image was not tested.

The containers of the simulated scenes are wide enough for the object in any orientation. A container that is narrower
than the object is long requires a certain orientation at the release. The planner therefore rotates such an object
along the longer side of the container during the transport. In the simulator, with the toy fish (104 mm) and a box of
124 x 76 mm (inside), 47 of 50 trials succeed; without the rotation 24 do, and in most others the gripper waits above
the container until the end of the trial.

The offsets reduce the error of the positions estimated from the first external image of 12 recorded trials, measured
against the wrist images, from 29 to 17 mm for the fish and from 31 to 14 mm for the centre of the box (medians). In a
simulated copy of these trials with the same layouts, dimensions and joint offsets, 102 of 120 trials succeed without
and 114 of 120 with the offsets in the file (40 trials each with both cameras available, with both occluded from the
first segment on, and with the measured effect of the real images on the projection network added; exact McNemar test,
p = 0.008).

The arm moves only on a request of the operator (initial pose, single segment or trial). Before execution, every
planned path is checked for collisions with the table, the container and the arm itself. The checks assume the
dimensions of our gripper; supervise the arm at all times.

## Repository structure

| Folder | Content |
|---|---|
| `fcpg/` | the library. The system consists of the `v21_*` modules: `v21_core.py` (reader, Actor and LeWM), `v21_memory.py` (FCPG reader), `v21_full_patch_lewm.py` (LeWM), `v21_picture_memory.py` (image memory), `v21_alignment_cem.py` and `v21_grasp_cem.py` (CEM planner), `wrist_token_memory.py` (propagation of the object position by proprioception), `v21_object_finder.py` (object localization), `v21_hand_forecast.py` (end-effector projection), `blank_pictures.py` (masking of the Actor's image input), `mirrored_actor.py` (Actor in the mirrored frame), `model_files.py` (paths of the weights), `v21_runtime.py` and `v21_live_service.py` (robot runtime and service). The `prod_v13` ... `prod_v20` modules remain because the v21 code depends on them |
| `scripts/` | the entry points, see below; the other scripts are modules imported by them |
| `tests/` | pytest: `python -m pytest tests/`. About 155 of 3,800 tests fail, in about 30 files; most of these still use stand-ins for older interfaces. Tests that need a GPU, other weights or an additional package are skipped |
| `adapters/`, `interfaces/`, `perception/` | the robot hardware (Feetech bus, cameras, safety) and its interfaces |
| `configs/`, `config/` | camera layouts, camera types, task and robot settings |
| `v10/` | the task contract used by the data loader |
| `sim/` | the simulator, see above; it executes the same robot code |
| `libero/` | the same four components for the Franka arm of LIBERO, as an independent package with its own requirements |
| `third_party/lewm` | LeWorldModel snapshot (MIT, see its `LICENSE` and `UPSTREAM.md`) |
| `third_party/so_arm100` | SO-ARM100 simulation assets (Apache-2.0, see its `LICENSE`) |

| Entry point | Function |
|---|---|
| `scripts/train_v21_horizon40.py` | trains the LeWM (`--lewm-only --full-patch-lewm`): Archive stage on the public recordings, then fish stage on the two demonstrations and the segments of autonomous rollouts |
| `scripts/train_v21_fcpg_actor.py` | trains the FCPG reader and the Actor: Archive stage, then fish stage |
| `scripts/package_v21_fcpg_actor_candidate.py` | packages a fish-stage checkpoint of the Actor |
| `scripts/package_v21_robot_lewm.py` | adds a LeWM to an Actor package and verifies it in the way the robot service loads it |
| `scripts/serve_so101_v21_research.py` | the robot service (HTTP), see [Robot service](#robot-service); `--released-system` runs the checkpoint of the release, which has not been tested on the real arm; `scripts/canary_so101_v21_research.py` checks a service without moving the arm |
| `scripts/measure_demonstrations.py` | measures appearance and dimensions of the object and the container on two demonstrations of the real arm; the result is the reference file of the robot service |
| `scripts/exam_v21_lewm_robot.py` | open-loop evaluation of the LeWM on held-out action segments of the real arm, with the images of one or both cameras removed for 0.5 to 16 s |
| `scripts/eval_v21_lewm_demo3.py` | open-loop evaluation of the LeWM on the held-out demonstration (demo 3) and the Archive validation rows |
| `scripts/select_v21_camera_layout_sources.py` | selects which recordings are used with both cameras and which with the external camera only |
| `scripts/build_v21_dinov3_features.py` | extracts the DINOv3-L features of the recordings (int8 tokens) |
| `scripts/make_camera_pictures.py` | renders images with randomized external camera poses for the end-effector projection network |
| `scripts/train_v21_hand_forecast.py` | trains the end-effector projection network |
| `scripts/make_finder_pictures.py` | renders such images with masks of procedurally generated objects and containers, for object localization in the external camera |
| `scripts/train_v21_external_finder.py` | fine-tunes the object localization network of the external camera on simulated and real images |
| `scripts/sim_exam_run.py` | closed-loop evaluation in the simulator; its options select occlusion, viewpoint changes, prolonged occlusion and the ablations |

## Training details

| Component | Configuration |
|---|---|
| LeWM | image memory of the last 30 images per camera (8 tokens each), balanced inputs, the control setting of the arm as an input; two passes over 1,481,603 Archive rows, then 1,000 fish-stage updates on demonstrations 0 and 1 and the segments of autonomous rollouts; loss: prediction + SIGReg (weight 0.02) |
| FCPG reader and Actor | random initialization, the same recordings (6 passes over the Archive rows), then 8,000 further Archive updates |
| Actor, fish stage | 2,000 updates of 64 rows, half Archive, half fish, with frozen reader and LeWM. In about 95 % of the fish rows the trajectory of demonstration 0 or 1 is transformed geometrically to other positions of the fish and the box |
| Object localization | 4,000 updates on frozen DINOv3-L features of the Archive recordings and of demonstrations 0 and 1 |
| Object localization, external camera | the network above, 12 further passes over 24,372 images of 2,031 randomized simulated scenes from all directions, with the fish, the paper box, and procedurally generated objects and containers; every batch also contains about 170 queries on real images: Archive wrist images and the external images of demonstrations 0 and 1 |
| End-effector projection | 293,800 images of 14,950 randomized simulated scenes, 13,950 of them with a different table, room and arm colour in every image; in about one of six images the arm is in or near its initial pose; every 50th scene is held out; 25 passes over the frozen DINOv3-L features |

Demonstration 3 is held out for evaluation. A recording is used with both cameras if its wrist camera has the same
mounting orientation as ours, and with the external camera only otherwise.

## Not included

- the data: the DINOv3-L feature store of the recordings, the camera and object feature tables, the packed action
  segments of the robot, and the parent checkpoint and the servo response file that the training programs read;
- the training code of two steps: the geometric transformation of the demonstrations in the fish stage of the Actor,
  and the object localization network;
- the program that determines the geometry of the wrist camera and the offsets of the joint zero positions from
  recordings of the arm; the robot service reads its results (`--alignment-response`, `arm-and-table.json`);
- configurable paths: some older modules still default to local folders.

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

The code and the files under [Models](#models) are released under the MIT License, see [`LICENSE`](LICENSE).
Third-party components keep their own licenses:

| Component | License |
|---|---|
| `third_party/lewm` (LeWorldModel) and the code in `fcpg/` adapted from it, such as `v21_lewm_standalone.py` and `regularization.py` | MIT, © 2026 Lucas Maes, see [`third_party/lewm/LICENSE`](third_party/lewm/LICENSE) |
| `third_party/so_arm100` (SO-ARM100) | Apache-2.0, see [`third_party/so_arm100/LICENSE`](third_party/so_arm100/LICENSE) |
| `sim/noise.py`, adapted from [ImageNet-C](https://github.com/hendrycks/robustness) | Apache-2.0 |
| DINOv3 weights, not included here | Meta's DINOv3 License |
