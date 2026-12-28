"""Names of the scene groups and of the evaluated systems on the command line.

The result files keep the short names of sim/exam.py, so that they remain comparable with those of earlier versions.
On the command line the following names are accepted as well:

  nominal                     no perturbation
  viewpoint, initial_state, instruction, illumination, background, image_noise, distractors, color
                              one perturbation each
  randomized                  domain randomization, with the object and the container of the demonstrations
  unseen                      domain randomization, with an unseen object and an unseen container
  ..._viewpoint               also with a perturbed viewpoint of the external camera
  ..._arbitrary_viewpoint     also with an arbitrary viewpoint of the external camera
  ..._mirrored                in the mirrored workspace
  unseen_color                object and container in other colours than in their demonstrations

  full, actor_only            the full system, the Actor alone
"""
GROUPS = dict(nominal="plain", viewpoint="camera", initial_state="robot_init", instruction="language",
              illumination="light", background="background", image_noise="noise", distractors="layout", color="color",
              randomized="random", randomized_viewpoint="random_camera", randomized_mirrored="random_mirrored",
              randomized_arbitrary_viewpoint="random_anywhere", unseen="new_things",
              unseen_viewpoint="new_things_camera", unseen_color="new_things_color",
              unseen_mirrored="new_things_mirrored", unseen_arbitrary_viewpoint="new_things_anywhere")
SYSTEMS = dict(full="control", actor_only="shadow")


def group(name):
    """The name of the group in sim/exam.py; `name` is a standard name or already this one."""
    return GROUPS.get(name, name)


def system(name):
    """The name of the system in sim/driver.py; `name` is a standard name or already this one."""
    return SYSTEMS.get(name, name)


def item(text):
    """'GROUP:INDEX' as (name of the group in sim/exam.py, index)."""
    name, index = text.split(":")
    return group(name), int(index)


def standard(name):
    """The standard name of a group of sim/exam.py."""
    return next((s for s, short in GROUPS.items() if short == name), name)
