"""Closed-loop evaluation on LIBERO, LIBERO-plus and LIBERO-Occ.

Every task is evaluated from the official initial states. The arm first waits for ten controller steps until all objects
are at rest. Then, every 0.5 s, both images and the proprioceptive readings are sent to serve.py, the planner may modify
the first five of the Actor's forty commands, and these five are executed (two controller steps of 0.05 s each), until
the simulator reports success or the step limit is reached: 220 steps for Spatial, 280 for Object, 300 for Goal, 520 for
LIBERO-10.

usage: python exam.py {libero,plus,occ} --server SOCKET --models FOLDER --out FOLDER [--workers 20]

A second call with the same --out resumes the evaluation; episodes that ended with an execution error are repeated.
"""
import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CAMERAS = ("robot0_eye_in_hand", "agentview")
LIMIT = dict(libero_spatial=220, libero_object=280, libero_goal=300, libero_10=520)
WAIT = 10
FIVE = 5                                   # commands executed between two observations


def plain(suite):
    return suite.removesuffix("_occluded")


def suites(benchmark_name):
    """{name: tasks and initial states of LIBERO's benchmark class}"""
    from libero.libero import benchmark
    classes = benchmark.get_benchmark_dict()
    if benchmark_name != "occ":
        return {n: classes[n]() for n in SUITES}

    def occluded(name):
        """The same tasks and instructions; the scene files and initial states are those of LIBERO-Occ."""
        class Occluded(benchmark.Benchmark):
            def __init__(self):
                super().__init__(task_order_index=0)
                self.name = f"{name}_occluded"
                self.tasks = [t._replace(problem_folder=self.name) for t in classes[name]().tasks]
                self.n_tasks = len(self.tasks)
        return Occluded()
    return {f"{n}_occluded": occluded(n) for n in SUITES}


def start_states(suite, t):
    import torch
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(allowed):
        return suite.get_task_init_states(t)


def draw_only_when_looked_at(env):
    """The simulator renders both cameras in every controller step, which takes most of its time, although only every
    tenth step is observed. The cameras are enabled for this step alone; their timers are set to the value they have
    at the beginning of a step, so that the images are identical."""
    inner, step, set_state, reset = env.env, env.step, env.set_init_state, env.env.reset
    count, cameras, clocks = [0], [], []

    def new_step(action):
        count[0] += 1
        now = count[0] % 10 == 0
        if now:
            for c, (sampled, timer) in zip(cameras, clocks):
                c.set_enabled(True)
                c._sampled, c._time_since_last_sample = sampled, timer
        out = step(action)
        if now:
            for c in cameras:
                c.set_enabled(False)
        return out

    def new_state(state):
        cameras[:] = [inner._observables[f"{c}_image"] for c in CAMERAS]
        out = set_state(state)
        clocks[:] = [(c._sampled, c._time_since_last_sample) for c in cameras]
        count[0] = 0
        for c in cameras:
            c.set_enabled(False)
        return out

    def new_reset(*args, **kwargs):
        for c in cameras:
            c.set_enabled(True)
        return reset(*args, **kwargs)
    env.step, env.set_init_state, inner.reset = new_step, new_state, new_reset
    return env


def reset(env, tries=50):
    """LIBERO's own env.reset() suppresses every exception and would retry indefinitely."""
    from robosuite.utils.errors import RandomizationError
    for _ in range(tries):
        try:
            return env.env.reset()
        except RandomizationError:
            pass
    raise RuntimeError(f"the things did not fit on the table in {tries} tries")


def episode(env, mapper, line, planner, reader, said, state, limit, noise=0, tape=None):
    """-> (success, controller steps, the instruction given to the policy). tape: a dict that receives the data needed
    by the training programs, see fcpg_libero/data.py"""
    from fcpg_libero import vision
    from fcpg_libero.control import OPEN
    reset(env)
    inner, obs = env.env, env.set_init_state(state)
    for _ in range(WAIT):
        obs = env.step([0.0] * 6 + [-1.0])[0]

    def joints():
        """seven joint positions (rad) and the gripper opening (m)"""
        jaw = obs["robot0_gripper_qpos"]
        return np.append(obs["robot0_joint_pos"], jaw[0] - jaw[1]).astype(np.float32)

    def pictures():
        small = [vision.resize(np.ascontiguousarray(obs[f"{c}_image"][::-1])) for c in CAMERAS]
        if noise:
            from fcpg_libero.plus_noise import add_noise
            small[1] = add_noise(small[1], noise)
        return np.stack(small)

    def note(**new):
        if tape is not None:
            for k, x in new.items():
                tape.setdefault(k, []).append(np.array(x))

    seen = pictures()
    things = inner.obj_body_id
    truth = lambda: dict(state=env.get_sim_state(), places=[env.sim.data.body_xpos[b] for b in things.values()])
    note(pictures=seen, q=joints(), **truth())
    task = said if reader is None else reader(line, said, seen)
    plan = None if planner is None else planner.start(env.sim, task)
    ask = dict(first=True, task=task, pictures=seen, q=joints(), commands=None, path=None)
    jaw = OPEN
    steps = 0
    done = False
    while True:
        commands = np.asarray(line(**ask))[:FIVE]
        if plan is not None:
            commands = plan(joints(), commands, jaw)
        path = [joints()]
        for command in commands:
            for _ in range(2):
                obs, _, ended, _ = env.step(mapper.action(command))
                steps += 1
                done = done or bool(ended) or bool(inner._check_success())
            path.append(joints())
            note(cmd=command, q=path[-1])
            if done or steps >= limit:
                return done, steps, task
        jaw, seen = float(commands[-1, 7]), pictures()
        note(pictures=seen, **truth())
        ask = dict(first=False, task=task, pictures=seen, q=path[-1], commands=commands, path=np.stack(path))


HERE = {}                                  # state of a worker process, kept between jobs


def begin(args):
    from fcpg_libero.planner import Line, Planner
    from fcpg_libero.words import Reader
    models = Path(args.models)
    HERE.update(args=args, suites=suites(args.benchmark), line=Line(args.server))
    HERE["planner"] = None if args.actor_only else Planner(HERE["line"], models, use_lewm=not args.no_lewm)
    HERE["reader"] = Reader(json.loads((models / "words.json").read_text())) if args.benchmark == "plus" else None


def keep(folder, tape, meta, names):
    """one episode in the format of the training programs: an image pair before every fifth command"""
    n = len(tape["pictures"])
    # if the task succeeds with the last of five commands, no image follows: this command is omitted
    t = min(len(tape["cmd"]), FIVE * n - 1)
    q, cmd, states = np.stack(tape["q"]), np.stack(tape["cmd"]).astype(np.float32), np.stack(tape["state"])
    truth = dict(names=names, places=np.stack(tape["places"]).round(4).tolist())
    folder.mkdir(parents=True)
    np.save(folder / "pictures.npy", np.stack(tape["pictures"]))
    np.savez(folder / "data.npz", q=q[:t + 1], cmd=cmd[:t], state=states)
    (folder / "meta.json").write_text(json.dumps(dict(meta, truth=truth)))


def work(job):
    """job: (suite, task, initial states) -> one row per initial state"""
    from fcpg_libero.control import JointTargetToOSC
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    name, t, states = job
    suite, env, rows = HERE["suites"][name], None, []
    task = suite.get_task(t)
    try:
        scene = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=scene, camera_heights=480, camera_widths=640,
            camera_names=list(CAMERAS))
        env.seed(0)
        # LIBERO-plus: applied to the downsampled image instead (plus_noise.py)
        noise, env.noise = getattr(env, "noise", 0), 0
        env, everything = draw_only_when_looked_at(env), start_states(suite, t)
        mapper = JointTargetToOSC(env)
        for i in states:
            began = time.time()
            tape = {} if HERE["args"].record else None
            done, steps, given = episode(env, mapper, HERE["line"], HERE["planner"], HERE["reader"],
                task.language, everything[i], LIMIT[plain(name)], noise, tape)
            if done and tape:
                keep(HERE["args"].record / f"ep_{name}_{t:04d}_{i:02d}", tape,
                    dict(task=given, suite=name, task_index=t, start=i, job=50 * t + i, success=True),
                    list(env.env.obj_body_id))
            rows.append(dict(suite=name, task=t, start=i, name=task.name, given=given, success=done,
                steps=steps, seconds=round(time.time() - began, 1)))
    except Exception as e:
        have = {r["start"] for r in rows}
        rows += [dict(suite=name, task=t, start=i, name=task.name, success=False,
            error=f"{type(e).__name__}: {e}"[:300]) for i in states if i not in have]
    finally:
        if env is not None:
            env.close()
    return rows


def table(rows, kinds=None):
    """prints the success rate of every suite and, for LIBERO-plus, of every perturbation category"""
    groups = {}
    for r in rows:
        for g in (r["suite"] if kinds is None else kinds[r["suite"], r["name"]], "all"):
            groups.setdefault(g, []).append(r["success"])
    for g, v in sorted(groups.items()):
        print(f"{g:28s} {sum(v):5d} of {len(v):5d}  {100 * sum(v) / len(v):5.1f} %")
    print("errors:", sum("error" in r for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("benchmark", choices=("libero", "plus", "occ"))
    ap.add_argument("--server", required=True, help="socket of serve.py")
    ap.add_argument("--models", required=True, help="folder of the released models")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=20,
        help="number of parallel simulations; each needs about 1 GB of memory")
    ap.add_argument("--episodes", type=int, default=None,
        help="initial states per task (LIBERO, LIBERO-Occ: 50; LIBERO-plus: 1)")
    ap.add_argument("--suites", nargs="+", default=None)
    ap.add_argument("--tasks", type=int, nargs="+", default=None)
    ap.add_argument("--part", default=None, metavar="K/N", help="only every N-th task, beginning with K")
    ap.add_argument("--record", type=Path, default=None,
        help="folder for the successful episodes, in the format of the training programs (then extract.py)")
    ap.add_argument("--actor-only", action="store_true", help="ablation: without the planner")
    ap.add_argument("--no-lewm", action="store_true",
        help="ablation: the planner assumes perfect tracking of all commands instead of using the LeWM prediction")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    many, file = args.episodes or (1 if args.benchmark == "plus" else 50), args.out / "episodes.jsonl"
    rows = [json.loads(l) for l in open(file)] if file.exists() else []
    rows = [r for r in rows if "error" not in r]
    have = {(r["suite"], r["task"], r["start"]) for r in rows}
    k, n = map(int, (args.part or "0/1").split("/"))
    every, jobs = suites(args.benchmark), []
    for name in args.suites or every:
        for t in args.tasks or range(every[name].n_tasks):
            left = [i for i in range(many) if (name, t, i) not in have] if t % n == k else []
            jobs += [(name, t, left[i:i + 10]) for i in range(0, len(left), 10)]
    print(len(rows), "episodes are there,", sum(len(j[2]) for j in jobs), "to go", flush=True)
    began, new = time.time(), 0
    with open(file, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        with multiprocessing.get_context("spawn").Pool(args.workers, begin, (args,), maxtasksperchild=20) as pool:
            for got in pool.imap_unordered(work, jobs):
                rows += got
                new += len(got)
                f.writelines(json.dumps(r) + "\n" for r in got)
                f.flush()
                if new // 100 != (new - len(got)) // 100:
                    speed, done = 3600 * new / (time.time() - began), sum(r["success"] for r in rows)
                    print(f"{time.strftime('%T')} {new} new episodes, {speed:.0f} an hour, "
                        f"{done} successes of {len(rows)}", flush=True)
    kinds = None
    if args.benchmark == "plus":
        from fcpg_libero.plus_noise import kinds_of_change
        kinds = kinds_of_change()
    table(rows, kinds)


if __name__ == "__main__":
    main()
