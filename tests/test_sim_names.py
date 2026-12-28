"""sim/names.py: the names of the command line refer to the groups, systems and settings of the short names."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from sim import exam, names

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_group_has_one_standard_name():
    assert sorted(names.GROUPS.values()) == sorted(exam.CATEGORIES)
    assert [names.standard(names.group(n)) for n in names.GROUPS] == list(names.GROUPS)


def test_the_short_names_remain_valid():
    assert [names.group(c) for c in exam.CATEGORIES] == list(exam.CATEGORIES)
    assert [names.system(m) for m in ("control", "shadow", "full", "actor_only")] == ["control", "shadow"] * 2


def test_options_of_earlier_versions_are_equivalent():
    parse = script("sim_exam_run").options().parse_args
    short = parse("out --categories random new_things_anywhere --indices 0 9 --modes control shadow --items random:3 "
                  "--dark-from 60 --kept-still --cover both --cover-from 50 --cover-seconds 8 --camera-moves-every 5 "
                  "--stored-camera --one-finder --shown-instead 1 --invisible".split())
    standard = parse("out --categories randomized unseen_arbitrary_viewpoint --indices 0 9 --modes full actor_only "
                     "--items randomized:3 --wrist-failure-onset 60 --no-propagation --occlude both "
                     "--occlusion-onset 50 --occlusion-duration 8 --viewpoint-interval 5 --fixed-camera-pose "
                     "--shared-localization --mismatched-demonstrations 1 --hidden-target".split())
    assert vars(short) == vars(standard)
    assert short.categories == ["random", "new_things_anywhere"] and short.items == [("random", 3)]
    assert (short.dark_from, short.cover, short.cover_from, short.cover_seconds) == (60., "both", 50., 8.)


def test_without_options_nothing_is_occluded_or_changed():
    args = script("sim_exam_run").options().parse_args("out --categories nominal --indices 0 1".split())
    assert args.modes == ["control", "shadow"] and args.categories == ["plain"]
    assert not any((args.dark_from, args.kept_still, args.cover, args.random_motion, args.no_world_model, args.items,
                    args.stored_camera, args.one_finder, args.shown_instead, args.invisible, args.references))


@pytest.mark.parametrize("group", ["plain", "random", "new_things_anywhere"])
def test_the_summary_contains_every_group(group, tmp_path, monkeypatch, capsys):
    lines = [dict(category=group, index=i, mode=m, fish_in_box=m == "control") for i in range(5) for m in
             ("control", "shadow")]
    (tmp_path / "results.jsonl").write_text("\n".join(map(json.dumps, lines)))
    monkeypatch.setattr(sys, "argv", ["summary", str(tmp_path / "results.jsonl"), "--json", str(tmp_path / "s.json")])
    script("sim_exam_summary").main()
    row, = json.loads((tmp_path / "s.json").read_text())
    assert (row["category"], row["items"], row["full"], row["actor"], row["verdict"]) == (group, 5, 5, 0,
                                                                                         "full system better")
    assert names.standard(group) in capsys.readouterr().out
