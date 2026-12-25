#!/usr/bin/env python3
"""Admitted grasp-family selector built strictly from existing table-plane law primitives.

Physical joint limits provenance:
  - Physical limits are SO101_POSITION_LOWER = [-100, -100, -100, -100, -100, 0] and
    SO101_POSITION_UPPER = [100, 100, 100, 100, 100, 100] (fcpg/so101_retrieval_mpc.py), as the robot
    service and the simulator use them.

Solver & tolerance provenance (zero duplicated Gauss-Newton, zero bare multipliers):
  - 4-DOF pose IK reuses AlignmentCEM._plane_law_solve directly with step support lifted
    (physical limits only), inheriting its exact residual, damping, stopping tolerance
    (PLANE_LAW_STOP_MM), iteration cap (PLANE_LAW_MAX_ITERS), and box QP (_solve_box_qp_4d).
  - Single pose tolerance pose_tol_mm = max(eps_mm, PLANE_LAW_STOP_MM), where eps_mm maps
    gate.interpolation_step_position through the local XY jaw Jacobian (same formula as
    _plane_law_solid_avoid). One predicate _pose_reached decides whether IK reached a pose.
  - Container solid is expanded horizontally by 1/2 projected finder grid cell along each wall
    normal plus pose_tol_mm (falling back to the unexpanded solid if no pose clears); pitch
    search tries pitch_demo_rad first, then steps outward by FD_STEP * ||dpitch / dq||_2 to
    the nearest admitted coarse pitch (no boundary-hugging bisection).
  - Family admission checks what must hold AT the grasp pose through the one gate
    V177ClearanceGate: open pose, closed pose, and closing motion q_open -> q_closed.
    Real first-step admission from the measured pose and lift-around-wall stay in _align
    and _plane_law_solid_avoid where the expected path is already gated.
  - Between admitted branches, selects minimum joint travel from q_measured in the law's
    own norm ||(q_target[:5] - q_measured[:5]) / STEP_SUPPORT_R_J||_2, statelessly per block.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

M_TO_MM = 1000.0                 # metre-to-millimetre unit conversion
RIGHT_ANGLE_DEG = 90.0           # jaws perpendicular to object axis
MIN_ROLL_RATE_RAD_PER_U = 1e-4   # upright/degenerate jaw-line yaw rate floor (matches v21_alignment_cem._align)
PITCH_MIN_RAD = -math.pi         # lower bound of downward gripper pitch hemisphere
PITCH_MAX_RAD = 0.0              # upper bound of downward gripper pitch hemisphere
BISECT_MID = 0.5                 # bisection interval midpoint
MAX_ROLL_IK_ROUNDS = 5           # cap on alternating (4-DOF IK, roll) updates; exits once |delta_roll| <= step_u


class _CameraHost:
    """Minimal host carrying only .camera so AlignmentCEM._plane_law_solve runs without duplication."""

    __slots__ = ("camera",)

    def __init__(self, camera: Any) -> None:
        self.camera = camera


def _jaw_xy_eps_mm(camera: Any, q_vec: np.ndarray, step_u: float) -> float:
    """Gate interpolation step mapped to XY mm (identical to AlignmentCEM._plane_law_solid_avoid)."""
    fd = np.repeat(np.asarray(q_vec, np.float64).reshape(1, 6), 5, axis=0)
    for j in range(4):
        fd[j + 1, j] += 1.0
    jaws = np.asarray(camera.jaw(fd), np.float64) * M_TO_MM
    jac_xy = (jaws[1:, :2] - jaws[0:1, :2]).T
    return float(max(step_u * float(np.max(np.linalg.norm(jac_xy, axis=0))), step_u))


def _pose_reached(res_mm: np.ndarray, pose_tol_mm: float) -> bool:
    """Single statement of when a 4-DOF pose [x, y, z, L_jaw * dpitch] counts as reached."""
    return bool(np.isfinite(res_mm).all() and float(np.linalg.norm(res_mm)) <= pose_tol_mm)


def _solve_law_4dof(
    host: _CameraHost,
    cem_mod: Any,
    q_seed: np.ndarray,
    target_xyz_mm: np.ndarray,
    pitch_target_rad: float,
    q4_roll: float,
    q5_grip: float,
    lower: np.ndarray,
    upper: np.ndarray,
    jaw_len_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Invoke AlignmentCEM._plane_law_solve directly with step support lifted (physical limits only)."""
    q_base = np.asarray(q_seed, np.float64).copy()
    q_base[cem_mod.ROLL] = float(q4_roll)
    q_base[5] = float(q5_grip)
    q_base[:4] = np.clip(q_base[:4], lower[:4], upper[:4])
    jw0, pt0, _ = cem_mod._camera_jaw_pitch_and_jac_mm(host.camera, q_base[None], jaw_len_mm, need_jac=False)
    jaw0_mm = np.asarray(jw0[0], np.float64)
    plane = dict(
        q_hat0=q_base,
        jaw0_mm=jaw0_mm,
        pitch0_rad=float(pt0[0]),
        jaw_length_mm=float(jaw_len_mm),
    )
    wanted_xyz = (np.asarray(target_xyz_mm, np.float64) - jaw0_mm)[None, :]
    lo4 = lower[:4] - q_base[:4]
    hi4 = upper[:4] - q_base[:4]
    offset, cand_res, _, _, _, _, _ = cem_mod.AlignmentCEM._plane_law_solve(
        host,
        plane,
        wanted_xyz,
        None,
        lo4,
        hi4,
        pitch_target_rad=float(pitch_target_rad),
        priority_on_bound=False,
    )
    q_sol = q_base.copy()
    q_sol[:4] = np.clip(q_base[:4] + offset[0], lower[:4], upper[:4])
    return q_sol, np.asarray(cand_res[0], np.float64)


def _roll_branch_targets(
    camera: Any,
    cem_mod: Any,
    q_ref: np.ndarray,
    axis_unit: np.ndarray,
    lo_roll: float,
    hi_roll: float,
) -> tuple[float | None, list[float], float | None]:
    """Return (near_roll, flip_rolls, rate) aligning jaw_line perpendicular to axis_unit at q_ref[:4]."""
    fd_step = float(cem_mod.FD_STEP)
    around = np.repeat(np.asarray(q_ref, np.float64)[None], 3, axis=0)
    around[1, cem_mod.ROLL] = min(hi_roll, float(q_ref[cem_mod.ROLL]) + fd_step)
    around[2, cem_mod.ROLL] = max(lo_roll, float(q_ref[cem_mod.ROLL]) - fd_step)
    dstep = float(around[1, cem_mod.ROLL] - around[2, cem_mod.ROLL])
    lines = np.asarray(camera.jaw_line(around), np.float64)
    if not np.isfinite(lines).all() or dstep < fd_step:
        return None, [], None
    normal = np.array([-float(axis_unit[1]), float(axis_unit[0])], dtype=np.float64)
    if float(normal @ lines[0]) < 0.0:
        normal = -normal
    turn = float(
        math.atan2(
            lines[0, 0] * normal[1] - lines[0, 1] * normal[0],
            float(lines[0] @ normal),
        )
    )
    yaw = np.arctan2(lines[1:, 1], lines[1:, 0])
    rate = float(np.angle(np.exp(1j * (yaw[0] - yaw[1])))) / dstep
    if not np.isfinite(rate) or abs(rate) < MIN_ROLL_RATE_RAD_PER_U:
        return None, [], None
    near = float(q_ref[cem_mod.ROLL] + turn / rate)
    step180 = abs(math.pi / rate)
    return near, [near + step180, near - step180], rate


def _pose_clears_container(gate: Any, q_pose: np.ndarray) -> bool:
    """Single-pose container check via stationary require_container_clearance (1 collision query)."""
    d_cont = gate.require_container_clearance(q_pose, np.repeat(q_pose[None], 5, axis=0))
    return d_cont is None or float(d_cont) >= 0.0


def _refine_coupled_pose(
    host: _CameraHost,
    cem_mod: Any,
    q_start: np.ndarray,
    target_xyz_mm: np.ndarray,
    pitch_rad: float,
    q5_grip: float,
    axis_unit: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    jaw_len_mm: float,
    pose_tol_mm: float,
    step_u: float,
) -> tuple[np.ndarray | None, bool, float | None]:
    """Converge alternating (4-DOF law IK, across-axis roll) until |delta_roll| <= step_u and pose_reached."""
    lo_r, hi_r = float(lower[cem_mod.ROLL]), float(upper[cem_mod.ROLL])
    q_cur = np.asarray(q_start, np.float64).copy()
    last_rate = None
    for _ in range(MAX_ROLL_IK_ROUNDS):
        q_cur, res = _solve_law_4dof(
            host, cem_mod, q_cur, target_xyz_mm, pitch_rad,
            float(q_cur[cem_mod.ROLL]), q5_grip, lower, upper, jaw_len_mm,
        )
        if not _pose_reached(res, pose_tol_mm):
            return None, False, last_rate
        n_u, _, rate = _roll_branch_targets(host.camera, cem_mod, q_cur, axis_unit, lo_r, hi_r)
        if n_u is None or rate is None or not (lo_r <= n_u <= hi_r):
            return None, True, last_rate
        last_rate = rate
        delta_r = abs(n_u - float(q_cur[cem_mod.ROLL]))
        q_cur[cem_mod.ROLL] = n_u
        if delta_r <= step_u:
            return q_cur, True, last_rate
    return q_cur, True, last_rate


def _solve_and_admit_pose_pair(
    host: _CameraHost,
    cem_mod: Any,
    gate: Any,
    q_seed: np.ndarray,
    q_meas: np.ndarray,
    object_xy_mm: np.ndarray,
    z_grasp_mm: float,
    pitch_rad: float,
    axis_unit: np.ndarray,
    branch: str,
    q5_open: float,
    q5_closed: float,
    lower: np.ndarray,
    upper: np.ndarray,
    jaw_len_mm: float,
    pose_tol_mm: float,
    step_u: float,
    roll_hint: float | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, bool, np.ndarray, float | None]:
    """Solve coupled (J0..J4) open & closed poses on requested branch and check AT-THE-POSE admission.

    Short-circuits via single-pose stationary container checks on q_closed and q_open before running
    the full interpolated closing-motion gate check (eliminating the d0 < 0 escape-rule loophole and
    redundant collisions on blocked poses). Returns (pair_or_None, ik4_reachable, q_warm, roll_used).
    """
    lo_r, hi_r = float(lower[cem_mod.ROLL]), float(upper[cem_mod.ROLL])
    roll_ref_u = float(q_meas[cem_mod.ROLL])
    tgt = np.array([float(object_xy_mm[0]), float(object_xy_mm[1]), float(z_grasp_mm)], dtype=np.float64)

    if roll_hint is not None and lo_r <= roll_hint <= hi_r:
        q_init = np.asarray(q_seed, np.float64).copy()
        q_init[cem_mod.ROLL] = float(roll_hint)
        q_cl, ik_cl, rate_cl = _refine_coupled_pose(
            host, cem_mod, q_init, tgt, pitch_rad, q5_closed, axis_unit,
            lower, upper, jaw_len_mm, pose_tol_mm, step_u,
        )
        if q_cl is None and not ik_cl and q_seed is not q_meas:
            q_init2 = np.asarray(q_meas, np.float64).copy()
            q_init2[cem_mod.ROLL] = float(roll_hint)
            q_cl, ik_cl, rate_cl = _refine_coupled_pose(
                host, cem_mod, q_init2, tgt, pitch_rad, q5_closed, axis_unit,
                lower, upper, jaw_len_mm, pose_tol_mm, step_u,
            )
        if q_cl is None:
            return None, ik_cl, q_seed, roll_hint
        rate = rate_cl
    else:
        q_try, res_try = _solve_law_4dof(
            host, cem_mod, q_seed, tgt, pitch_rad,
            float(np.clip(roll_ref_u, lo_r, hi_r)), q5_closed, lower, upper, jaw_len_mm,
        )
        if not _pose_reached(res_try, pose_tol_mm):
            if q_seed is not q_meas:
                q_try, res_try = _solve_law_4dof(
                    host, cem_mod, q_meas, tgt, pitch_rad,
                    float(np.clip(roll_ref_u, lo_r, hi_r)), q5_closed, lower, upper, jaw_len_mm,
                )
            if not _pose_reached(res_try, pose_tol_mm):
                return None, False, q_seed, roll_hint
        near_u, flip_us, rate = _roll_branch_targets(host.camera, cem_mod, q_try, axis_unit, lo_r, hi_r)
        if near_u is None or rate is None:
            return None, True, q_try, None
        cands = [near_u] if branch == "near" else flip_us
        valid = [r for r in cands if lo_r <= r <= hi_r]
        if not valid:
            return None, True, q_try, None
        q_try[cem_mod.ROLL] = min(valid, key=lambda r: abs(r - roll_ref_u))
        q_cl, ik_cl, rate_cl = _refine_coupled_pose(
            host, cem_mod, q_try, tgt, pitch_rad, q5_closed, axis_unit,
            lower, upper, jaw_len_mm, pose_tol_mm, step_u,
        )
        if q_cl is None:
            return None, ik_cl, q_try, float(q_try[cem_mod.ROLL])
        if rate_cl is not None:
            rate = rate_cl

    roll_used = float(q_cl[cem_mod.ROLL])

    # Fast 1-collision container check on q_closed before solving q_open
    if not _pose_clears_container(gate, q_cl):
        return None, True, q_cl, roll_used

    # One grasp height = the jaw-midpoint height at the held reading (the jaw state the closing band was
    # measured in). The open pose keeps the closed pose's fixed-finger height, so with the jaws open its midpoint
    # reads higher by the open-minus-held midpoint height of this arm pose.
    q_op_init = q_cl.copy()
    q_op_init[5] = q5_open
    z_pair_mm = np.asarray(host.camera.jaw(np.stack((q_op_init, q_cl))), np.float64)[:, 2] * M_TO_MM
    tgt_open = tgt + np.array([0.0, 0.0, float(z_pair_mm[0] - z_pair_mm[1])], dtype=np.float64)
    q_op, ik_op, rate_op = _refine_coupled_pose(
        host, cem_mod, q_op_init, tgt_open, pitch_rad, q5_open, axis_unit,
        lower, upper, jaw_len_mm, pose_tol_mm, step_u,
    )
    if q_op is None:
        return None, ik_op, q_cl, roll_used

    rate_use = rate_op if rate_op is not None else rate
    yaw_tol_deg = math.degrees(abs(rate_use) * float(cem_mod.FD_STEP))
    ac_cl = float(cem_mod.across_deg({"direction": axis_unit}, host.camera.jaw_line(q_cl[None]))[0])
    ac_op = float(cem_mod.across_deg({"direction": axis_unit}, host.camera.jaw_line(q_op[None]))[0])
    if min(ac_cl, ac_op) < RIGHT_ANGLE_DEG - yaw_tol_deg:
        return None, True, q_cl, roll_used

    # Fast 1-collision container check on q_open before full closing-motion check
    if not _pose_clears_container(gate, q_op):
        return None, True, q_cl, roll_used

    # Both endpoints have d_container >= 0, so require_planned checks table + full 0.25u close path without escape rule
    ramp = np.asarray(cem_mod.RAMP, np.float64)[:, None]
    try:
        gate.require_planned(q_op, q_op[None] + ramp * (q_cl - q_op)[None])
    except RuntimeError:
        return None, True, q_cl, roll_used
    return (q_op, q_cl), True, q_cl, roll_used


def _expanded_box_solid(camera: Any, cem_mod: Any, box_solid: Any, pose_tol_mm: float) -> Any:
    """Expand box_solid horizontally by 1/2 projected finder grid cell along each wall normal + pose_tol_mm."""
    if (
        box_solid is None
        or int(getattr(box_solid, "cells", 0) or 0) <= 0
        or getattr(camera, "raw_size", None) is None
        or not hasattr(camera, "project")
        or not hasattr(camera, "point_on_plane")
    ):
        return box_solid
    params = (
        float(box_solid.centre[0]), float(box_solid.centre[1]), float(box_solid.turn),
        float(box_solid.length), float(box_solid.width), float(box_solid.height),
    )
    px = np.asarray(camera.project(cem_mod.cuboid_corners(params, camera.table_z)), np.float64)
    if not np.isfinite(px).all():
        return box_solid
    raw_w, raw_h = camera.raw_size
    band = (float(cem_mod.IMAGE) - float(raw_h) * float(cem_mod.IMAGE) / float(raw_w)) / 2.0
    px_c = np.column_stack((
        np.clip(px[:, 0], 0.0, float(cem_mod.IMAGE)),
        np.clip(px[:, 1], band, float(cem_mod.IMAGE) - band),
    ))
    poly = np.asarray(cem_mod._hull(px_c), np.float64)
    if len(poly) < 3:
        return box_solid
    area_px2 = BISECT_MID * abs(float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])))
    if area_px2 <= 0.0:
        return box_solid
    cell_px = math.sqrt(area_px2 / float(box_solid.cells))
    c0 = np.array([float(box_solid.centre[0]), float(box_solid.centre[1]), float(camera.table_z)], np.float64)
    p0 = np.asarray(camera.project(c0[None])[0], np.float64)
    pu = camera.point_on_plane(p0 + np.array([cell_px, 0.0]), 0.0)
    pv = camera.point_on_plane(p0 + np.array([0.0, cell_px]), 0.0)
    if pu is None or pv is None:
        return box_solid
    vu = np.asarray(pu, np.float64)[:2] - c0[:2]
    vv = np.asarray(pv, np.float64)[:2] - c0[:2]
    c_t, s_t = math.cos(float(box_solid.turn)), math.sin(float(box_solid.turn))
    e_l = np.array([c_t, s_t], np.float64)
    e_w = np.array([-s_t, c_t], np.float64)
    tol_m = float(pose_tol_mm) / M_TO_MM
    dl = BISECT_MID * (abs(float(e_l @ vu)) + abs(float(e_l @ vv))) + tol_m
    dw = BISECT_MID * (abs(float(e_w @ vu)) + abs(float(e_w @ vv))) + tol_m
    return cem_mod.BoxSolid(
        box_solid.centre, float(box_solid.turn),
        float(box_solid.length) + 2.0 * dl, float(box_solid.width) + 2.0 * dw,
        float(box_solid.height), float(box_solid.overlap), int(box_solid.cells),
        source=box_solid.source,
    )


def _branch_best_pitch(
    *,
    branch: str,
    host: _CameraHost,
    cem_mod: Any,
    gate: Any,
    q_meas: np.ndarray,
    object_xy_mm: np.ndarray,
    z_grasp_mm: float,
    pitch_demo_rad: float,
    axis_unit: np.ndarray,
    q5_open: float,
    q5_closed: float,
    lower: np.ndarray,
    upper: np.ndarray,
    jaw_len_mm: float,
    pose_tol_mm: float,
    step_u: float,
    coarse_pitch_rad: float,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Find the nearest admitted coarse pitch to pitch_demo_rad in one roll branch."""
    demo_pair, demo_ik_ok, q_demo_warm, roll_demo = _solve_and_admit_pose_pair(
        host, cem_mod, gate, q_meas, q_meas, object_xy_mm, z_grasp_mm,
        pitch_demo_rad, axis_unit, branch, q5_open, q5_closed, lower, upper,
        jaw_len_mm, pose_tol_mm, step_u, roll_hint=None,
    )
    if demo_pair is not None:
        return pitch_demo_rad, demo_pair[0], demo_pair[1]

    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for sign in (-1.0, +1.0):
        k = 1
        q_warm = q_demo_warm
        r_hint = roll_demo
        had_ik_ok = demo_ik_ok
        while True:
            dp_mag = k * coarse_pitch_rad
            if best is not None and dp_mag >= best[0]:
                break
            p_cand = pitch_demo_rad + sign * dp_mag
            if p_cand < PITCH_MIN_RAD or p_cand > PITCH_MAX_RAD:
                break
            pair, ik_ok, q_warm, r_hint = _solve_and_admit_pose_pair(
                host, cem_mod, gate, q_warm, q_meas, object_xy_mm, z_grasp_mm,
                p_cand, axis_unit, branch, q5_open, q5_closed, lower, upper,
                jaw_len_mm, pose_tol_mm, step_u, roll_hint=r_hint,
            )
            if ik_ok:
                had_ik_ok = True
            elif had_ik_ok:
                # Exited the connected IK-reachable pitch interval on this side.
                break
            if pair is not None:
                if best is None or dp_mag < best[0]:
                    best = (dp_mag, p_cand, pair[0], pair[1])
                break
            k += 1

    if best is None:
        return None
    return best[1], best[2], best[3]


def _travel_norm(q_target: np.ndarray, q_measured: np.ndarray, step_support_r_j: np.ndarray) -> float:
    """Joint travel from measured pose in the plane-law solve's own STEP_SUPPORT_R_J norm."""
    dq = np.asarray(q_target, np.float64)[:5] - np.asarray(q_measured, np.float64)[:5]
    return float(np.linalg.norm(dq / np.asarray(step_support_r_j, np.float64)[:5]))


def select_grasp_family(
    *,
    object_xy_mm: Any,
    object_axis: Any,
    box_solid: Any,
    gate: Any,
    camera: Any,
    q_measured: Any,
    task_geometry: dict[str, Any] | None,
    lower: Any = None,
    upper: Any = None,
    q5_open: float | None = None,
) -> tuple[np.ndarray | None, str | None, float | None, dict[str, Any]]:
    """Pure grasp-family selector: choose the admitted grasp target from the free (branch, pitch) family.

    Returns (target_q_open, branch, pitch_rad, record).
    """
    import fcpg.v21_alignment_cem as cem_mod
    from fcpg.so101_retrieval_mpc import SO101_POSITION_LOWER, SO101_POSITION_UPPER

    tg = task_geometry if isinstance(task_geometry, dict) else {}
    if tg.get("grasp_pitch_rad") is None or not math.isfinite(float(tg["grasp_pitch_rad"])):
        rec = dict(
            branch=None,
            pitch_deg=None,
            d_pitch_deg=None,
            travel=None,
            near_admitted=False,
            flip_admitted=False,
            reason="no demonstrated pitch",
            grasp_family="legacy",
        )
        return None, None, None, rec

    pitch_demo_rad = float(tg["grasp_pitch_rad"])
    q_meas = np.asarray(q_measured, np.float64).reshape(6)
    obj_xy = np.asarray(object_xy_mm, np.float64).reshape(2)
    ax = np.asarray(object_axis, np.float64).reshape(2)
    ax_norm = float(np.linalg.norm(ax))
    if not (np.isfinite(q_meas).all() and np.isfinite(obj_xy).all() and np.isfinite(ax).all() and ax_norm > 0.0):
        rec = dict(
            branch=None,
            pitch_deg=None,
            d_pitch_deg=None,
            travel=None,
            near_admitted=False,
            flip_admitted=False,
            reason="invalid inputs",
            grasp_family="none",
        )
        return None, None, None, rec
    axis_unit = ax / ax_norm

    lo = np.asarray(SO101_POSITION_LOWER if lower is None else lower, np.float64).reshape(6)
    hi = np.asarray(SO101_POSITION_UPPER if upper is None else upper, np.float64).reshape(6)

    table_z_mm = float(camera.table_z) * M_TO_MM
    if tg.get("grasp_jaw_mid_clearance_mm") is not None:
        grasp_mid_cl = float(tg["grasp_jaw_mid_clearance_mm"])
    elif tg.get("closing_band_low_mm") is not None and tg.get("closing_band_high_mm") is not None:
        grasp_mid_cl = BISECT_MID * (float(tg["closing_band_low_mm"]) + float(tg["closing_band_high_mm"]))
    else:
        rec = dict(
            branch=None,
            pitch_deg=None,
            d_pitch_deg=None,
            travel=None,
            near_admitted=False,
            flip_admitted=False,
            reason="no demonstrated grasp height",
            grasp_family="legacy",
        )
        return None, None, None, rec

    z_grasp_mm = table_z_mm + grasp_mid_cl
    q5_closed = float(tg["grasp_jaw_reading"])
    q5_open = float(cem_mod.RELEASE_OPEN) if q5_open is None else float(q5_open)
    wall_h_mm = float(tg["container_wall_height_mm"])
    obj_l_mm = float(tg["object_length_mm"])
    jaw_gap_mm = float(tg["grasp_jaw_gap_mm"])

    jaw_len_mm = float(camera.jaw_length_mm())
    step_u = float(gate.interpolation_step_position)
    fd_step = float(cem_mod.FD_STEP)
    eps_mm = _jaw_xy_eps_mm(camera, q_meas, step_u)
    pose_tol_mm = max(eps_mm, float(cem_mod.PLANE_LAW_STOP_MM))

    _, _, jac0 = cem_mod._camera_jaw_pitch_and_jac_mm(camera, q_meas[None], jaw_len_mm, need_jac=True)
    pitch_grad_rad_per_u = float(np.linalg.norm(jac0[0, 3, :] / jaw_len_mm))
    eps_pitch_rad = max(step_u * pitch_grad_rad_per_u, step_u / max(jaw_len_mm, 1.0))
    coarse_pitch_rad = max(fd_step * pitch_grad_rad_per_u, eps_pitch_rad)

    host = _CameraHost(camera)
    step_r_j = np.asarray(cem_mod.STEP_SUPPORT_R_J, np.float64)

    # Preserve caller's gate solid state so this function is strictly pure (skip redundant swap if identical)
    st = getattr(gate, "_solid_state", None)
    prev_solid = None if st is None else st.solid
    prev_wh_mm = None if (st is None or st.wall_height_m is None) else float(st.wall_height_m) * M_TO_MM
    prev_holding = False if st is None else bool(st.holding)
    prev_dims = None if (st is None or st.model is None) else getattr(st.model, "_obj_dims", None)
    search_solid = _expanded_box_solid(camera, cem_mod, box_solid, pose_tol_mm)
    solids = (search_solid, box_solid) if (search_solid is not None and search_solid != box_solid) else (box_solid,)
    gate_changed = False
    try:
        near_res = flip_res = None
        for cand_solid in solids:
            need_sync = not (
                not gate_changed
                and st is not None
                and st.solid == cand_solid
                and not st.holding
                and (cand_solid is None or (prev_wh_mm is not None and abs(prev_wh_mm - wall_h_mm) <= 1e-6))
            )
            if need_sync:
                gate_changed = True
                if cand_solid is not None:
                    gate.set_container_solid(
                        cand_solid,
                        wall_height_mm=wall_h_mm,
                        holding=False,
                        object_length_mm=obj_l_mm,
                        grasp_jaw_gap_mm=jaw_gap_mm,
                        grasp_jaw_reading=q5_closed,
                    )
                else:
                    gate.set_container_solid(None)

            near_res = _branch_best_pitch(
                branch="near", host=host, cem_mod=cem_mod, gate=gate,
                q_meas=q_meas, object_xy_mm=obj_xy, z_grasp_mm=z_grasp_mm,
                pitch_demo_rad=pitch_demo_rad, axis_unit=axis_unit,
                q5_open=q5_open, q5_closed=q5_closed, lower=lo, upper=hi,
                jaw_len_mm=jaw_len_mm, pose_tol_mm=pose_tol_mm, step_u=step_u,
                coarse_pitch_rad=coarse_pitch_rad,
            )
            flip_res = _branch_best_pitch(
                branch="flip", host=host, cem_mod=cem_mod, gate=gate,
                q_meas=q_meas, object_xy_mm=obj_xy, z_grasp_mm=z_grasp_mm,
                pitch_demo_rad=pitch_demo_rad, axis_unit=axis_unit,
                q5_open=q5_open, q5_closed=q5_closed, lower=lo, upper=hi,
                jaw_len_mm=jaw_len_mm, pose_tol_mm=pose_tol_mm, step_u=step_u,
                coarse_pitch_rad=coarse_pitch_rad,
            )
            if near_res is not None or flip_res is not None:
                break
    finally:
        if gate_changed:
            if prev_solid is None:
                gate.set_container_solid(None)
            else:
                gate.set_container_solid(
                    prev_solid,
                    wall_height_mm=prev_wh_mm,
                    holding=prev_holding,
                    object_length_mm=None if prev_dims is None else prev_dims[0],
                    grasp_jaw_gap_mm=None if prev_dims is None else prev_dims[1],
                    grasp_jaw_reading=None if prev_dims is None else prev_dims[2],
                )

    cands: list[tuple[str, float, np.ndarray, np.ndarray, float, float]] = []
    near_t = flip_t = None
    near_p_deg = flip_p_deg = None
    if near_res is not None:
        p_n, qop_n, qcl_n = near_res
        near_t = _travel_norm(qop_n, q_meas, step_r_j)
        near_p_deg = math.degrees(p_n)
        cands.append(("near", p_n, qop_n, qcl_n, abs(p_n - pitch_demo_rad), near_t))
    if flip_res is not None:
        p_f, qop_f, qcl_f = flip_res
        flip_t = _travel_norm(qop_f, q_meas, step_r_j)
        flip_p_deg = math.degrees(p_f)
        cands.append(("flip", p_f, qop_f, qcl_f, abs(p_f - pitch_demo_rad), flip_t))

    if not cands:
        rec = dict(
            branch=None,
            pitch_deg=None,
            d_pitch_deg=None,
            travel=None,
            near_admitted=False,
            flip_admitted=False,
            reason="no admitted pose",
            grasp_family="none",
            pose_tol_mm=round(pose_tol_mm, 3),
            pitch_step_deg=round(math.degrees(coarse_pitch_rad), 3),
            eps_pitch_deg=round(math.degrees(eps_pitch_rad), 3),
        )
        return None, None, None, rec

    cands.sort(key=lambda c: (c[5], 0 if c[0] == "near" else 1))
    reason = "min_step_support_travel"

    br, p_rad, q_op, _, abs_dp, travel = cands[0]
    if len(cands) == 1:
        reason = f"only_{br}_admitted"
    elif abs_dp <= eps_pitch_rad and br == "near":
        reason = "demonstrated_pose_admitted"

    rec = dict(
        branch=br,
        pitch_deg=round(math.degrees(p_rad), 3),
        d_pitch_deg=round(math.degrees(p_rad - pitch_demo_rad), 3),
        travel=round(travel, 4),
        near_admitted=bool(near_res is not None),
        flip_admitted=bool(flip_res is not None),
        reason=reason,
        grasp_family="admitted",
        roll_target_units=round(float(q_op[cem_mod.ROLL]), 2),
        near_pitch_deg=None if near_p_deg is None else round(near_p_deg, 3),
        flip_pitch_deg=None if flip_p_deg is None else round(flip_p_deg, 3),
        near_travel=None if near_t is None else round(near_t, 4),
        flip_travel=None if flip_t is None else round(flip_t, 4),
        pose_tol_mm=round(pose_tol_mm, 3),
        pitch_step_deg=round(math.degrees(coarse_pitch_rad), 3),
        eps_pitch_deg=round(math.degrees(eps_pitch_rad), 3),
    )
    return q_op, br, float(p_rad), rec
