"""The configuration of the released system in the robot service (fcpg/released_system.py). No arm, no weights."""
import pytest

from scripts import serve_so101_v21_research as serve

RELEASED = ["--released-system", "control", "--alignment-response", "wrist-camera.json"]


@pytest.mark.parametrize("option", (["--committed-grasp"], ["--trial-max-blocks", "12"], ["--raw-actor"],
                                    ["--alignment-steer-approach"]))
def test_its_configuration_is_fixed(option, capsys):
    with pytest.raises(SystemExit):
        serve.main(RELEASED + option)
    assert "--released-system fixes its own configuration" in capsys.readouterr().err


def test_it_needs_the_wrist_camera_of_the_arm(capsys):
    with pytest.raises(SystemExit):
        serve.main(RELEASED[:2])
    assert "--alignment-response" in capsys.readouterr().err


def test_every_fixed_option_exists():
    assert serve.RELEASED_FIXES <= {action.dest for action in serve.build_parser()._actions}


def test_the_ablation_of_the_lewm_and_the_table_limits_are_not_fixed():
    arguments = serve.build_parser().parse_args(RELEASED + [
        "--alignment-dynamics", "commands", "--table-clearance-floor-mm", "-10", "--table-clearance-plan-mm", "-6"])
    assert arguments.alignment_dynamics == "commands"
    assert not serve.RELEASED_FIXES & {"alignment_dynamics", "table_clearance_floor_mm", "table_clearance_plan_mm"}
