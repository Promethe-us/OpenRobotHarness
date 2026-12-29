"""Inter-arm collision clearance and repeated-failure transaction ledger for Season II."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core_hw.urdf_spec import RobotSpec


def _append_dex_spheres(
    spheres: list[tuple[np.ndarray, float]],
    robot: RobotSpec,
    arm: str,
    q_arm: np.ndarray,
    q_hand: np.ndarray | None,
    labels: list[str] | None = None,
) -> list[tuple[np.ndarray, float]]:
    links = robot.finger_links_xyz(arm, q_arm, q_hand, include_pad=True)
    if not isinstance(links, dict):
        return spheres
    out = list(spheres)
    for group_name, entries in links.items():
        if not isinstance(entries, dict):
            continue
        rad = 0.026 if group_name == "palm" else 0.011
        pts: list[np.ndarray] = []
        for name, raw_pt in sorted(entries.items()):
            if name == "pad":
                continue
            p = np.asarray(raw_pt, dtype=np.float64)
            if p.size == 3 and np.all(np.isfinite(p)):
                p3 = p.reshape(3)
                pts.append(p3)
                out.append((p3, rad))
        if group_name != "palm" and len(pts) >= 2:
            for i in range(len(pts) - 1):
                out.append((0.5 * (pts[i] + pts[i + 1]), rad))
            # The last joint curls independently of the penultimate phalanx.
            # Aim each distal capsule along the actual pad axis, terminating at
            # the pad surface rather than extending beyond it by a sphere radius.
            if "pad" in entries:
                v_tip = np.asarray(entries["pad"], dtype=np.float64) - pts[-1]
                length = float(np.linalg.norm(v_tip))
                if length > rad:
                    end = pts[-1] + (1.0 - rad / length) * v_tip
                    out.extend([(0.5 * (pts[-1] + end), rad), (end, rad)])
                if labels is not None:
                    labels.extend([group_name] * (len(out) - len(labels)))
                continue
            v_tip = pts[-1] - pts[-2]
            nv = float(np.linalg.norm(v_tip))
            if nv > 1e-4:
                u_tip = v_tip / nv
                out.append((pts[-1] + 0.014 * u_tip, 0.011))
                out.append((pts[-1] + 0.025 * u_tip, 0.010))
        if labels is not None:
            labels.extend([group_name] * (len(out) - len(labels)))
    palm_raw = (links.get("palm") or {}).get("base")
    if palm_raw is not None:
        palm_p = np.asarray(palm_raw, dtype=np.float64).reshape(-1)
        knuckles: list[np.ndarray] = []
        for fn in ("index", "middle", "ring"):
            k_raw = (links.get(fn) or {}).get("link2")
            if k_raw is not None:
                kp = np.asarray(k_raw, dtype=np.float64).reshape(-1)
                if kp.size == 3 and np.all(np.isfinite(kp)):
                    knuckles.append(kp)
        if palm_p.size == 3 and np.all(np.isfinite(palm_p)) and knuckles:
            mid_palm = 0.5 * (palm_p + np.mean(np.asarray(knuckles, dtype=np.float64), axis=0))
            out.append((mid_palm, 0.022))
            if labels is not None:
                labels.append("palm")
    return out


def _inflate_distal(spheres: list[tuple[np.ndarray, float]], pad_m: float) -> list[tuple[np.ndarray, float]]:
    pad = max(0.0, min(0.06, float(pad_m)))
    if pad <= 0.0 or not spheres:
        return spheres
    out = list(spheres)
    c_last, r_last = out[-1]
    out[-1] = (c_last, float(r_last) + pad)
    return out


def arm_obb_signed_gap(
    robot: RobotSpec,
    q_left: np.ndarray,
    g_left: float,
    q_right: np.ndarray,
    g_right: float,
    *,
    include_fingers: bool = False,
    q_hand_left: np.ndarray | None = None,
    q_hand_right: np.ndarray | None = None,
    held_pad_l_m: float = 0.0,
    held_pad_r_m: float = 0.0,
    witness: dict | None = None,
) -> float:
    """Minimum signed sphere-clearance (m) between left and right URDF arm chains."""
    _ = g_left, g_right
    s_l = robot.arm_chain_spheres("left", q_left)
    s_r = robot.arm_chain_spheres("right", q_right)
    is_dex_fingers = bool(include_fingers and robot.cfg_spec.is_dex_hand)
    if is_dex_fingers:
        # Strip distal parallel-jaw approximation balls and use slim flange + accurate palm/finger spheres
        if len(s_l) >= 3:
            s_l = s_l[:-2]
        if len(s_r) >= 3:
            s_r = s_r[:-2]
        if s_l:
            s_l[-1] = (s_l[-1][0], min(float(s_l[-1][1]), 0.040))
        if s_r:
            s_r[-1] = (s_r[-1][0], min(float(s_r[-1][1]), 0.040))
        left_names = ["arm"] * len(s_l) if witness is not None else None
        right_names = ["arm"] * len(s_r) if witness is not None else None
        s_l = _append_dex_spheres(s_l, robot, "left", q_left, q_hand_left, left_names)
        s_r = _append_dex_spheres(s_r, robot, "right", q_right, q_hand_right, right_names)
    else:
        if not include_fingers and len(s_l) > 2 and len(s_r) > 2:
            s_l = s_l[:-1]
            s_r = s_r[:-1]
        s_l = _inflate_distal(s_l, held_pad_l_m)
        s_r = _inflate_distal(s_r, held_pad_r_m)

    c_l = np.asarray([s[0] for s in s_l], dtype=np.float64)
    r_l = np.asarray([s[1] for s in s_l], dtype=np.float64)
    c_r = np.asarray([s[0] for s in s_r], dtype=np.float64)
    r_r = np.asarray([s[1] for s in s_r], dtype=np.float64)
    dists = np.linalg.norm(c_l[:, None, :] - c_r[None, :, :], axis=2) - (r_l[:, None] + r_r[None, :])
    if dists.shape[0] > 1 and dists.shape[1] > 1:
        dists[0, 0] = np.inf
    if witness is not None:
        i, j = np.unravel_index(dists.argmin(), dists.shape)
        delta = c_l[i] - c_r[j]
        distance = float(np.linalg.norm(delta))
        witness.clear()
        witness.update(left=left_names[i] if is_dex_fingers else "arm",
                       right=right_names[j] if is_dex_fingers else "arm",
                       gap_mm=round(float(dists[i, j]) * 1000, 2),
                       left_center_xyz=c_l[i].round(5).tolist(), right_center_xyz=c_r[j].round(5).tolist(),
                       left_away=(delta / distance).round(5).tolist() if distance > 1e-8 else None)
    return float(np.min(dists))


def arm_scene_signed_gap(
    robot: RobotSpec,
    q_arm: np.ndarray,
    arm: str,
    ws_field: Any,
    *,
    q_waist: np.ndarray | None = None,
    held_extent_m: float = 0.0,
    margin_m: float = 0.010,
    ignore_target_xy: tuple[float, float] | None = None,
    ignore_radius_m: float = 0.0,
    include_fingers: bool = False,
    q_hand: np.ndarray | None = None,
) -> tuple[bool, float, str]:
    """Check distal forearm/wrist-cuff/flange/tip/held-extent clearance against static scene `H_t(x, y)`."""
    if ws_field is None or not ws_field.has_obstacles():
        return True, 1.0, ""
    all_s = robot.arm_chain_spheres(arm, q_arm, q_waist=q_waist)
    tail = all_s[max(0, len(all_s) - 6) :]
    n_tail = len(tail)
    spheres: list[tuple[np.ndarray, float]] = []
    tip_indices: set[int] = set()
    for idx, (c, r) in enumerate(tail):
        from_end = n_tail - 1 - idx
        if from_end >= 3:
            r_cap = min(float(r), 0.045)
        elif from_end == 2:
            r_cap = min(float(r), 0.040)
        else:
            r_cap = min(float(r), 0.035)
            tip_indices.add(len(spheres))
        spheres.append((np.asarray(c, dtype=np.float64), r_cap))

    if float(held_extent_m) > 0.0:
        T_fl = robot.fk(arm, q_arm, q_waist=q_waist)
        p_held = T_fl[:3, 3] + T_fl[:3, :3] @ (robot.tip_offset_xyz + float(held_extent_m) * robot.u_fwd)
        tip_indices.add(len(spheres))
        spheres.append((p_held, 0.025))

    if include_fingers and robot.cfg_spec.is_dex_hand:
        n_before = len(spheres)
        spheres = _append_dex_spheres(spheres, robot, arm, q_arm, q_hand)
        tip_indices.update(range(n_before, len(spheres)))

    ok, min_gap, worst_xyz = ws_field.check_spheres_clearance(
        spheres,
        margin_m=margin_m,
        ignore_center_xy=ignore_target_xy,
        ignore_radius_m=ignore_radius_m,
        ignore_indices=tip_indices,
    )
    if ok:
        return True, float(min_gap), ""
    at_list = [round(float(v), 3) for v in worst_xyz] if worst_xyz is not None else [0.0, 0.0, 0.0]
    return False, float(min_gap), f"SCENE_OBSTACLE_COLLISION(arm={arm}, gap={min_gap * 1000.0:.1f}mm, at={at_list})"


class MotionLedger:
    """Tracks repeated failed poses to prevent infinite retry loops on identical targets."""

    def __init__(self, pos_tol_m: float = 0.015):
        self.pos_tol_m = float(pos_tol_m)
        self._failures: list[tuple[str, np.ndarray, str]] = []

    def record(self, arm: str, p_fl: np.ndarray, reason: str) -> int:
        p = np.asarray(p_fl, dtype=np.float64).reshape(3)
        self._failures.append((arm, p.copy(), str(reason)))
        return self.count_matches(arm, p)

    def count_matches(self, arm: str, T_or_p: np.ndarray) -> int:
        arr = np.asarray(T_or_p, dtype=np.float64)
        p = arr[:3, 3] if arr.shape == (4, 4) else arr.reshape(3)
        return sum(1 for a, fp, _ in self._failures if a == arm and float(np.linalg.norm(fp - p)) <= self.pos_tol_m)

    def clear(self) -> None:
        self._failures.clear()
