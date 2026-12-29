"""Declarative CAD-derived effector geometry profiles for `robot_compiler`.

Pure NumPy module with zero simulator, Pinocchio, URDF, or depth dependencies.
Adapters pass a profile name (or custom `GripperInnerWallProfile`) for grippers,
or a fingertip coordinate dict for dexterous hands.

Canonical gripper frame centered at `grasp_xyz`:
  - `u_side = R[:, 0]` (pad width axis, orthonormal `u_jaw x u_fwd`)
  - `u_jaw  = R[:, 1]` (jaw opening axis)
  - `u_fwd  = R[:, 2]` (forward approach axis toward distal tips)

Each inner-wall contour vertex is `(fwd_m, side_m, jaw_recess_m)`:
  - `fwd  = fwd_m + pad_advance_m`
  - `jaw  = sign_jaw * (0.5 * jaw_gap_m + jaw_recess_m)`
  - `side = side_m`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .contracts import EffectorGeometry3D


@dataclass(frozen=True)
class JawInnerWallSpec:
    """Closed polyline contour of a single jaw's physical inner clamping face."""

    sign_jaw: float
    contour_f_s_r: tuple[tuple[float, float, float], ...]
    tip_contact_fwd_m: float


@dataclass(frozen=True)
class GripperInnerWallProfile:
    """Per-embodiment inner-wall gripping-region profile measured from CAD meshes."""

    name: str
    jaws: tuple[JawInnerWallSpec, ...]
    default_gap_m: float
    max_gap_m: float
    rear_yoke_fwd_m: float = -0.050
    rear_base_half_gap_m: float = 0.016
    rear_style: str = "linkage"  # "linkage" | "rail"


_CTEK90D_PROFILE = GripperInnerWallProfile(
    name="ctek90d",
    jaws=(
        JawInnerWallSpec(
            sign_jaw=1.0,
            contour_f_s_r=(
                (-0.015, -0.0115, 0.0),
                (0.027, -0.0115, 0.0),
                (0.027, 0.0115, 0.0),
                (-0.015, 0.0115, 0.0),
            ),
            tip_contact_fwd_m=0.024,
        ),
        JawInnerWallSpec(
            sign_jaw=-1.0,
            contour_f_s_r=(
                (-0.015, -0.0115, 0.0),
                (0.027, -0.0115, 0.0),
                (0.027, 0.0115, 0.0),
                (-0.015, 0.0115, 0.0),
            ),
            tip_contact_fwd_m=0.024,
        ),
    ),
    default_gap_m=0.090,
    max_gap_m=0.090,
    rear_yoke_fwd_m=-0.056,
    rear_base_half_gap_m=0.016,
    rear_style="linkage",
)

# Asymmetric OmniPicker inner walls measured from inner_link4.dae & outer_link4.dae,
# shifted by -0.017m from closed (q=0) to open-pose baseline to match `pad_advance_m`.
_OMNIPICKER_PROFILE = GripperInnerWallProfile(
    name="omnipicker",
    jaws=(
        JawInnerWallSpec(
            sign_jaw=1.0,
            contour_f_s_r=(
                (-0.053, -0.0103, 0.0045),
                (-0.032, -0.0108, 0.0),
                (-0.003, -0.0093, 0.0),
                (-0.003, 0.0093, 0.0),
                (-0.032, 0.0108, 0.0),
                (-0.053, 0.0103, 0.0045),
            ),
            tip_contact_fwd_m=-0.003,
        ),
        JawInnerWallSpec(
            sign_jaw=-1.0,
            contour_f_s_r=(
                (-0.059, -0.0295, 0.0045),
                (-0.033, -0.0295, 0.0),
                (-0.023, -0.0245, 0.0),
                (-0.007, -0.0112, 0.0),
                (-0.007, 0.0112, 0.0),
                (-0.023, 0.0245, 0.0),
                (-0.033, 0.0295, 0.0),
                (-0.059, 0.0295, 0.0045),
            ),
            tip_contact_fwd_m=-0.007,
        ),
    ),
    default_gap_m=0.140,
    max_gap_m=0.140,
    rear_yoke_fwd_m=-0.097,
    rear_base_half_gap_m=0.020,
    rear_style="linkage",
)

# ARX sharp-taper V-tweezer pads measured from gripper_active_link.STL / acone colliders
_ARX_PROFILE = GripperInnerWallProfile(
    name="arx",
    jaws=(
        JawInnerWallSpec(
            sign_jaw=1.0,
            contour_f_s_r=(
                (-0.030, -0.0175, 0.0035),
                (-0.014, -0.0105, 0.0008),
                (-0.005, -0.0050, 0.0),
                (0.015, -0.0050, 0.0),
                (0.015, 0.0050, 0.0),
                (-0.005, 0.0050, 0.0),
                (-0.014, 0.0105, 0.0008),
                (-0.030, 0.0175, 0.0035),
            ),
            tip_contact_fwd_m=0.014,
        ),
        JawInnerWallSpec(
            sign_jaw=-1.0,
            contour_f_s_r=(
                (-0.030, -0.0175, 0.0035),
                (-0.014, -0.0105, 0.0008),
                (-0.005, -0.0050, 0.0),
                (0.015, -0.0050, 0.0),
                (0.015, 0.0050, 0.0),
                (-0.005, 0.0050, 0.0),
                (-0.014, 0.0105, 0.0008),
                (-0.030, 0.0175, 0.0035),
            ),
            tip_contact_fwd_m=0.014,
        ),
    ),
    default_gap_m=0.088,
    max_gap_m=0.088,
    rear_yoke_fwd_m=-0.048,
    rear_base_half_gap_m=0.014,
    rear_style="rail",
)

# AgileX long-taper trapezoidal pads measured from piper gripper_active_link.STL
_AGILEX_PROFILE = GripperInnerWallProfile(
    name="agilex",
    jaws=(
        JawInnerWallSpec(
            sign_jaw=1.0,
            contour_f_s_r=(
                (-0.043, -0.0180, 0.0020),
                (-0.020, -0.0150, 0.0007),
                (0.015, -0.0117, 0.0),
                (0.015, 0.0117, 0.0),
                (-0.020, 0.0150, 0.0007),
                (-0.043, 0.0180, 0.0020),
            ),
            tip_contact_fwd_m=0.014,
        ),
        JawInnerWallSpec(
            sign_jaw=-1.0,
            contour_f_s_r=(
                (-0.043, -0.0180, 0.0020),
                (-0.020, -0.0150, 0.0007),
                (0.015, -0.0117, 0.0),
                (0.015, 0.0117, 0.0),
                (-0.020, 0.0150, 0.0007),
                (-0.043, 0.0180, 0.0020),
            ),
            tip_contact_fwd_m=0.014,
        ),
    ),
    default_gap_m=0.080,
    max_gap_m=0.080,
    rear_yoke_fwd_m=-0.056,
    rear_base_half_gap_m=0.014,
    rear_style="rail",
)

_GENERIC_PARALLEL_PROFILE = GripperInnerWallProfile(
    name="generic_parallel",
    jaws=(
        JawInnerWallSpec(
            sign_jaw=1.0,
            contour_f_s_r=(
                (-0.016, -0.010, 0.0),
                (0.020, -0.010, 0.0),
                (0.020, 0.010, 0.0),
                (-0.016, 0.010, 0.0),
            ),
            tip_contact_fwd_m=0.018,
        ),
        JawInnerWallSpec(
            sign_jaw=-1.0,
            contour_f_s_r=(
                (-0.016, -0.010, 0.0),
                (0.020, -0.010, 0.0),
                (0.020, 0.010, 0.0),
                (-0.016, 0.010, 0.0),
            ),
            tip_contact_fwd_m=0.018,
        ),
    ),
    default_gap_m=0.080,
    max_gap_m=0.090,
    rear_yoke_fwd_m=-0.045,
    rear_base_half_gap_m=0.015,
    rear_style="rail",
)

GRIPPER_INNER_WALL_PROFILES: dict[str, GripperInnerWallProfile] = {}
_PROFILE_ALIASES: dict[str, str] = {}


def register_gripper_profile(
    profile: GripperInnerWallProfile,
    aliases: tuple[str, ...] = (),
) -> None:
    """Register a declarative gripper inner-wall profile and optional lookup aliases."""
    key = profile.name.strip().lower()
    GRIPPER_INNER_WALL_PROFILES[key] = profile
    _PROFILE_ALIASES[key] = key
    for al in aliases:
        _PROFILE_ALIASES[al.strip().lower()] = key


register_gripper_profile(
    _CTEK90D_PROFILE,
    aliases=("zhiyuan_gripper_ctek90d", "g2_crsb_90d", "g2_crsb_90d_wbc", "g2_90d", "swiftpicker"),
)
register_gripper_profile(
    _OMNIPICKER_PROFILE,
    aliases=("zhiyuan_gripper_omnipicker", "g1_omnipicker", "g2_omnipicker", "g2_crsb_omnipicker"),
)
register_gripper_profile(
    _ARX_PROFILE,
    aliases=("arx_gripper", "arx_acone", "arx_x5"),
)
register_gripper_profile(
    _AGILEX_PROFILE,
    aliases=("agilex_gripper", "piper", "aloha"),
)
register_gripper_profile(_GENERIC_PARALLEL_PROFILE, aliases=("generic", "parallel"))


def resolve_gripper_profile(name: str) -> GripperInnerWallProfile:
    """Resolve a profile name or embodiment/ee_type alias to its inner-wall profile."""
    key = str(name or "").strip().lower()
    if key in _PROFILE_ALIASES:
        return GRIPPER_INNER_WALL_PROFILES[_PROFILE_ALIASES[key]]
    # Substring fallback for variant names (e.g. G2_omnipicker_scoop, G2_90d_gp)
    for alias, canon in _PROFILE_ALIASES.items():
        if alias in ("generic", "parallel", "generic_parallel"):
            continue
        if alias in key:
            return GRIPPER_INNER_WALL_PROFILES[canon]
    return _GENERIC_PARALLEL_PROFILE


DEX_FINGER_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
DEX_FINGER_SHORT: dict[str, str] = {
    "thumb": "T",
    "index": "I",
    "middle": "M",
    "ring": "R",
    "pinky": "P",
}
DEX_FINGER_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "thumb": (255, 55, 55),
    "index": (45, 235, 85),
    "middle": (65, 165, 255),
    "ring": (255, 215, 0),
    "pinky": (235, 75, 255),
}

_DEX_CANON_ORDER: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("thumb_tip", "T", DEX_FINGER_COLORS_RGB["thumb"]),
    ("index_tip", "I", DEX_FINGER_COLORS_RGB["index"]),
    ("middle_tip", "M", DEX_FINGER_COLORS_RGB["middle"]),
    ("ring_tip", "R", DEX_FINGER_COLORS_RGB["ring"]),
    ("pinky_tip", "P", DEX_FINGER_COLORS_RGB["pinky"]),
)


def _held_box_edges(
    p: np.ndarray,
    R: np.ndarray,
    held_box_size: tuple[float, float, float] | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if held_box_size is None:
        return []
    u_fwd = R[:, 2]
    hx, hy, hz = [0.5 * float(x) for x in held_box_size]
    corners_loc = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    c_world = (R @ corners_loc.T).T + p + u_fwd * hz
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    return [(c_world[a], c_world[b]) for a, b in edges]


def _default_topdown_rot() -> np.ndarray:
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )


def make_gripper_inner_wall_3d(
    arm: str,
    grasp_xyz: np.ndarray,
    *,
    profile_name: str = "generic_parallel",
    profile: GripperInnerWallProfile | None = None,
    rot_world: np.ndarray | None = None,
    jaw_gap_m: float = 0.06,
    pad_advance_m: float = 0.0,
    jaw_mirror: bool = False,
    is_holding: bool = False,
    grip_transition: str = "none",
    held_box_size: tuple[float, float, float] | None = None,
    include_rear_yoke: bool = True,
) -> EffectorGeometry3D:
    """Build embodiment-specific inner-wall gripping-region contours at `grasp_xyz`."""
    prof = profile if profile is not None else resolve_gripper_profile(profile_name)
    p = np.asarray(grasp_xyz, dtype=np.float64).reshape(3)
    R = _default_topdown_rot() if rot_world is None else np.asarray(rot_world, dtype=np.float64).reshape(3, 3)

    u_side = R[:, 0]
    u_jaw = R[:, 1]
    u_fwd = R[:, 2]
    half_g = 0.5 * max(0.008, float(jaw_gap_m))
    adv = float(pad_advance_m)

    inner_loops: list[np.ndarray] = []
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    contact_pts: list[np.ndarray] = []
    base_pts: list[np.ndarray] = []

    yoke_f = float(prof.rear_yoke_fwd_m) + adv
    base_hg = float(prof.rear_base_half_gap_m)

    for jaw in prof.jaws:
        sj = -float(jaw.sign_jaw) if jaw_mirror else float(jaw.sign_jaw)
        pts_w = np.empty((len(jaw.contour_f_s_r), 3), dtype=np.float64)
        min_f_val = float("inf")
        min_f_recess = 0.0
        for idx, (f_m, s_m, r_m) in enumerate(jaw.contour_f_s_r):
            fm_f = float(f_m)
            rm_f = float(r_m)
            pts_w[idx] = p + (fm_f + adv) * u_fwd + float(s_m) * u_side + sj * (half_g + rm_f) * u_jaw
            if fm_f < min_f_val:
                min_f_val = fm_f
                min_f_recess = rm_f
        inner_loops.append(pts_w)
        # Subtle pad-center depth tick mark at the grasp plane (fwd = adv)
        c_mid = p + adv * u_fwd + sj * half_g * u_jaw
        segments.append((c_mid - 0.004 * u_side, c_mid + 0.004 * u_side))
        if include_rear_yoke:
            # Optional rear gripper jaw arm / rail connection (omitted by default to reduce clutter)
            rear_f = (min_f_val if np.isfinite(min_f_val) else -0.015) + adv
            rear_j = sj * (half_g + min_f_recess)
            p_rear = p + rear_f * u_fwd + rear_j * u_jaw
            if prof.rear_style == "rail":
                p_elbow = p + yoke_f * u_fwd + rear_j * u_jaw
                p_base = p + yoke_f * u_fwd + sj * base_hg * u_jaw
                segments.append((p_rear, p_elbow))
                segments.append((p_elbow, p_base))
            else:
                p_base = p + yoke_f * u_fwd + sj * base_hg * u_jaw
                segments.append((p_rear, p_base))
            base_pts.append(p_base)
        # Distal tip center anchor for ground-drop pins
        tip_w = p + (float(jaw.tip_contact_fwd_m) + adv) * u_fwd + sj * half_g * u_jaw
        contact_pts.append(tip_w)

    if include_rear_yoke and len(base_pts) >= 2:
        segments.append((base_pts[0], base_pts[1]))
        base_mid = 0.5 * (base_pts[0] + base_pts[1])
        segments.append((base_mid, base_mid - 0.016 * u_fwd))

    return EffectorGeometry3D(
        arm=arm,
        grasp_xyz=p,
        segments=segments,
        contact_pts=contact_pts,
        held_box_segments=_held_box_edges(p, R, held_box_size if is_holding else None),
        is_holding=is_holding,
        grip_transition=grip_transition,
        inner_wall_loops=inner_loops,
        contact_labels=[],
        contact_colors=[],
        render_mode="inner_wall",
        effector_kind=prof.name,
    )


def make_dex_skeleton_3d(
    arm: str,
    grasp_xyz: np.ndarray,
    finger_links_map: Mapping[str, Mapping[str, np.ndarray | list[float]]],
    *,
    effector_kind: str = "wuji",
    is_holding: bool = False,
    grip_transition: str = "none",
    held_box_size: tuple[float, float, float] | None = None,
) -> EffectorGeometry3D:
    """Build full color-coded 5-finger articulated joint skeleton (palm -> joints -> pad)."""
    p = np.asarray(grasp_xyz, dtype=np.float64).reshape(3)
    palm_raw = (finger_links_map.get("palm") or {}).get("base")
    palm_xyz = None if palm_raw is None else np.asarray(palm_raw, dtype=np.float64).reshape(3)

    finger_chains: list[tuple[str, tuple[int, int, int], np.ndarray]] = []
    contact_pts: list[np.ndarray] = []
    contact_labels: list[str] = []
    contact_colors: list[tuple[int, int, int]] = []

    for fname in DEX_FINGER_ORDER:
        seg = finger_links_map.get(fname)
        if not seg:
            continue
        col = DEX_FINGER_COLORS_RGB[fname]
        lbl = DEX_FINGER_SHORT[fname]
        pts_list: list[np.ndarray] = []
        if palm_xyz is not None:
            pts_list.append(palm_xyz.copy())
        for lk in ("link1", "link2", "link3", "link4", "pad"):
            if lk in seg:
                pts_list.append(np.asarray(seg[lk], dtype=np.float64).reshape(3))
        if len(pts_list) < 2:
            continue
        chain_arr = np.vstack(pts_list)
        finger_chains.append((lbl, col, chain_arr))
        contact_pts.append(chain_arr[-1].copy())
        contact_labels.append(lbl)
        contact_colors.append(col)

    return EffectorGeometry3D(
        arm=arm,
        grasp_xyz=p,
        segments=[],
        contact_pts=contact_pts,
        held_box_segments=_held_box_edges(p, _default_topdown_rot(), held_box_size if is_holding else None),
        is_holding=is_holding,
        grip_transition=grip_transition,
        inner_wall_loops=[],
        contact_labels=contact_labels,
        contact_colors=contact_colors,
        palm_xyz=palm_xyz,
        finger_chains=finger_chains,
        render_mode="dex_skeleton",
        effector_kind=str(effector_kind or "wuji"),
    )


def fingertips_from_links_map(
    finger_links_map: Mapping[str, Mapping[str, np.ndarray | list[float]]],
) -> dict[str, np.ndarray]:
    """Extract distal pad (fallback link4) 3D fingertip coordinates from `finger_links_xyz`."""
    out: dict[str, np.ndarray] = {}
    for fname in DEX_FINGER_ORDER:
        seg = finger_links_map.get(fname)
        if not seg:
            continue
        raw = seg.get("pad")
        if raw is None:
            raw = seg.get("link4")
        if raw is None:
            raw = seg.get("link3")
        if raw is not None:
            out[f"{fname}_tip"] = np.asarray(raw, dtype=np.float64).reshape(3)
    palm_raw = (finger_links_map.get("palm") or {}).get("base")
    if palm_raw is not None:
        out["palm"] = np.asarray(palm_raw, dtype=np.float64).reshape(3)
    return out


def make_dex_fingertips_3d(
    arm: str,
    grasp_xyz: np.ndarray,
    fingertip_map: Mapping[str, np.ndarray],
    *,
    effector_kind: str = "wuji",
    is_holding: bool = False,
    grip_transition: str = "none",
    held_box_size: tuple[float, float, float] | None = None,
) -> EffectorGeometry3D:
    """Build a clean fingertip-dot representation for dexterous hands (no fake jaw box)."""
    p = np.asarray(grasp_xyz, dtype=np.float64).reshape(3)
    contact_pts: list[np.ndarray] = []
    contact_labels: list[str] = []
    contact_colors: list[tuple[int, int, int]] = []
    seen_keys: set[str] = set()

    for key, label, color in _DEX_CANON_ORDER:
        if key in fingertip_map:
            contact_pts.append(np.asarray(fingertip_map[key], dtype=np.float64).reshape(3))
            contact_labels.append(label)
            contact_colors.append(color)
            seen_keys.add(key)

    # Support arbitrary non-5-finger dex hands without ignoring unknown tip entries
    if not contact_pts:
        fallback_colors = (
            (255, 85, 85),
            (75, 235, 115),
            (75, 195, 255),
            (235, 110, 255),
            (255, 225, 70),
        )
        idx_f = 0
        for k, v in fingertip_map.items():
            kl = str(k).strip().lower()
            if kl == "palm" or kl in seen_keys:
                continue
            contact_pts.append(np.asarray(v, dtype=np.float64).reshape(3))
            contact_labels.append(f"F{idx_f + 1}")
            contact_colors.append(fallback_colors[idx_f % len(fallback_colors)])
            idx_f += 1

    return EffectorGeometry3D(
        arm=arm,
        grasp_xyz=p,
        segments=[],
        contact_pts=contact_pts,
        held_box_segments=_held_box_edges(p, _default_topdown_rot(), held_box_size if is_holding else None),
        is_holding=is_holding,
        grip_transition=grip_transition,
        inner_wall_loops=[],
        contact_labels=contact_labels,
        contact_colors=contact_colors,
        render_mode="fingertips",
        effector_kind=str(effector_kind or "wuji"),
    )
