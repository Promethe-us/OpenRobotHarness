"""Risk-controlled tail-probability prefix commit policy and anti-deadlock guard."""

from __future__ import annotations

from dataclasses import dataclass, field

from .contracts import CommitDecision, DecisionResult, StageOp


@dataclass
class PrefixPolicyConfig:
    policy_mode: str = "noul_monotonic"  # "noul_monotonic" | "tail_prob"
    tau_base: float = 0.45
    tau_post_contact: float = 0.50
    stage_noul_floor: float = 0.32
    post_contact_noul_floor: float = 0.36
    s1_commit0_veto_prob: float = 0.70
    auto_break_fine_insert: bool = True
    calib_floor: float = 0.15
    use_stage_noul: bool = True
    use_noul_cliff: bool = False
    noul_drop_delta: float = 0.28
    noul_drop_ceiling: float = 0.55
    max_occluded_retries: int = 2
    deadlock_cautious_commit0_max: float = 0.85


@dataclass
class DeadlockTracker:
    """Tracks repeated `k*=0` blocks (any reason) so the compiler never locks up the agent."""

    last_key: str = ""
    consecutive_blocks: int = 0
    consecutive_occluded: int = 0
    history: list[str] = field(default_factory=list)

    def record(self, key: str, decision: CommitDecision) -> str:
        if decision.k_star == 0:
            if key == self.last_key:
                self.consecutive_blocks += 1
            else:
                self.last_key = key
                self.consecutive_blocks = 1
                self.consecutive_occluded = 0
            if decision.stop_reason == "OCCLUDED_UNCERTAIN":
                self.consecutive_occluded += 1
            else:
                self.consecutive_occluded = 0
            self.history.append(key)
            if self.consecutive_blocks >= 2:
                return (
                    f"ANTI_DEADLOCK: Repeatedly blocked at same state "
                    f"(reason={decision.stop_reason}, k*=0 x{self.consecutive_blocks}). "
                    "Reposition camera/clearance or pass verify_mode='skip' for a single cautious probe."
                )
        else:
            self.last_key = ""
            self.consecutive_blocks = 0
            self.consecutive_occluded = 0
        return ""

    def resolve(
        self,
        key: str,
        decision: CommitDecision,
        cand_ops: list[StageOp],
        config: PrefixPolicyConfig | None = None,
    ) -> CommitDecision:
        """Record a decision; on repeated k*=0 blocks at identical state, cautiously release S1."""
        if decision.k_star > 0:
            self.last_key = ""
            self.consecutive_blocks = 0
            self.consecutive_occluded = 0
            return decision
        note = self.record(key, decision)
        if decision.decision is not None:
            p_c0 = float(decision.decision.commit_probs.get(0, decision.tail_prob))
        else:
            p_c0 = float(decision.tail_prob)
        c0_max = (
            float(config.deadlock_cautious_commit0_max)
            if config is not None
            else 0.85
        )
        if (
            self.consecutive_blocks >= 2
            and decision.calibration_ok
            and len(cand_ops) >= 1
            and p_c0 < c0_max
        ):
            self.last_key = ""
            self.consecutive_blocks = 0
            self.consecutive_occluded = 0
            if decision.decision is not None and decision.decision.stage_safe_probs:
                s1_conf = float(decision.decision.stage_safe_probs.get(1, 1.0 - p_c0))
            else:
                s1_conf = max(0.0, min(1.0, 1.0 - p_c0))
            adv = (
                f"ANTI_DEADLOCK: Auto-committed single cautious stage S1 after repeated k*=0 "
                f"({decision.stop_reason}, p_commit0={p_c0:.2f}) at identical state "
                f"(Pass-1 IK verified); remaining stages held for fresh view."
            )
            return CommitDecision(
                k_star=1,
                total_stages=decision.total_stages,
                tail_prob=round(float(s1_conf), 4),
                threshold_used=decision.threshold_used,
                stop_reason=(decision.stop_reason if len(cand_ops) > 1 else "ALL_SAFE"),
                calibration_ok=True,
                decision=decision.decision,
                advisory=adv,
            )
        if note:
            merged_adv = f"{decision.advisory}; {note}".strip("; ")
            return CommitDecision(
                k_star=decision.k_star,
                total_stages=decision.total_stages,
                tail_prob=decision.tail_prob,
                threshold_used=decision.threshold_used,
                stop_reason=decision.stop_reason,
                calibration_ok=decision.calibration_ok,
                decision=decision.decision,
                advisory=merged_adv,
            )
        return decision


def compute_tail_probs(commit_probs: dict[int, float], total_stages: int) -> dict[int, float]:
    """Compute P(safe >= k) = sum_{j=k..M} P(j) over normalized commit distribution."""
    total_mass = sum(max(0.0, float(commit_probs.get(j, 0.0))) for j in range(total_stages + 1))
    if total_mass <= 1e-9:
        return {k: 0.0 for k in range(total_stages + 1)}
    norm = {j: max(0.0, float(commit_probs.get(j, 0.0))) / total_mass for j in range(total_stages + 1)}
    tails: dict[int, float] = {}
    running = 0.0
    for k in range(total_stages, -1, -1):
        running += norm[k]
        tails[k] = min(1.0, running)
    return tails


def select_commit_prefix(
    ops: list[StageOp],
    decision: DecisionResult,
    *,
    config: PrefixPolicyConfig | None = None,
    tau_base: float | None = None,
    tau_post_contact: float | None = None,
    stage_noul_floor: float | None = None,
    calib_floor: float | None = None,
    use_stage_noul: bool | None = None,
    use_noul_cliff: bool | None = None,
) -> CommitDecision:
    """Select the longest monotonic prefix `S1..Sk*` meeting tail-probability safety bounds."""
    cfg = config or PrefixPolicyConfig()
    t_base = cfg.tau_base if tau_base is None else float(tau_base)
    t_post = cfg.tau_post_contact if tau_post_contact is None else float(tau_post_contact)
    noul_floor = cfg.stage_noul_floor if stage_noul_floor is None else float(stage_noul_floor)
    c_floor = cfg.calib_floor if calib_floor is None else float(calib_floor)
    check_noul = cfg.use_stage_noul if use_stage_noul is None else bool(use_stage_noul)
    check_cliff = cfg.use_noul_cliff if use_noul_cliff is None else bool(use_noul_cliff)

    m = len(ops)
    if m == 0:
        return CommitDecision(
            k_star=0,
            total_stages=0,
            tail_prob=1.0,
            threshold_used=t_base,
            stop_reason="ALL_SAFE",
            calibration_ok=True,
            decision=decision,
        )

    # Graceful pass-through on transport / timeout fallback so live control never stalls.
    if decision.fallback:
        return CommitDecision(
            k_star=m,
            total_stages=m,
            tail_prob=1.0,
            threshold_used=t_base,
            stop_reason="ALL_SAFE",
            calibration_ok=True,
            decision=decision,
            advisory=f"decision_fallback={decision.fallback}: committed Pass-1 verified prefix",
        )

    if decision.calibration_ok_prob < c_floor:
        return CommitDecision(
            k_star=0,
            total_stages=m,
            tail_prob=0.0,
            threshold_used=c_floor,
            stop_reason="CALIBRATION_DRIFT",
            calibration_ok=False,
            decision=decision,
            advisory=(
                f"Extrinsic projection mismatch suspected (calibration_ok={decision.calibration_ok_prob:.2f}). "
                "Prefer same-frame relative visual servoing instead of absolute world projection."
            ),
        )

    # Use noul_monotonic when configured, stage_safe_probs are present, and caller didn't override tau_base explicitly.
    use_noul_mono = (
        cfg.policy_mode == "noul_monotonic"
        and bool(decision.stage_safe_probs)
        and tau_base is None
        and tau_post_contact is None
        and check_noul
    )
    if use_noul_mono:
        k_star = 0
        last_thresh = cfg.stage_noul_floor
        min_conf = 1.0
        stop_reason = decision.stop_reason or "ALL_SAFE"
        advisory = ""
        prev_noul: float | None = None
        for k in range(1, m + 1):
            op = ops[k - 1]
            if op.verify_mode == "skip":
                k_star = k
                continue
            if cfg.auto_break_fine_insert and op.after_contact and op.intent == "INSERT":
                stop_reason = "POST_CONTACT_VERIFY"
                advisory = (
                    "Paused at pre-insert hover after contact so fresh views / "
                    "relative_servo_align can verify held alignment."
                )
                break
            if bool(op.kwargs.get("_head_self_occluded", False)):
                k_star = k
                cur_noul_occ = float(decision.stage_safe_probs.get(k, 1.0))
                if (
                    cur_noul_occ < (cfg.post_contact_noul_floor if op.after_contact else noul_floor)
                    or decision.stop_reason in ("COLLISION_RISK", "OCCLUDED_UNCERTAIN", "MISALIGNED")
                ) and "head_t0_self_occlusion_exempt" not in advisory:
                    advisory = f"{advisory}; head_t0_self_occlusion_exempt".strip("; ")
                continue
            floor_k = (
                cfg.post_contact_noul_floor if op.after_contact else noul_floor
            )
            last_thresh = floor_k
            cur_noul = float(decision.stage_safe_probs.get(k, 1.0))
            noul_ok = cur_noul >= floor_k
            if (
                noul_ok
                and k == 1
                and float(decision.commit_probs.get(0, 0.0)) >= cfg.s1_commit0_veto_prob
                and cur_noul < floor_k + 0.12
            ):
                noul_ok = False
            if (
                noul_ok
                and check_cliff
                and prev_noul is not None
                and (prev_noul - cur_noul) >= cfg.noul_drop_delta
                and cur_noul <= cfg.noul_drop_ceiling
            ):
                noul_ok = False
            if noul_ok:
                k_star = k
                min_conf = min(min_conf, cur_noul)
                prev_noul = cur_noul
            else:
                if stop_reason == "ALL_SAFE":
                    stop_reason = "POST_CONTACT_VERIFY" if op.after_contact else "MISALIGNED"
                break
        if k_star == m:
            stop_reason = "ALL_SAFE"
        conf_out = (
            min_conf
            if k_star > 0
            else float(
                decision.commit_probs.get(
                    0, max(0.0, 1.0 - float(decision.stage_safe_probs.get(1, 0.0)))
                )
            )
        )
        return CommitDecision(
            k_star=k_star,
            total_stages=m,
            tail_prob=round(float(conf_out), 4),
            threshold_used=round(float(last_thresh), 4),
            stop_reason=stop_reason,
            calibration_ok=True,
            decision=decision,
            advisory=advisory,
        )

    tails = compute_tail_probs(decision.commit_probs, m)
    k_star = 0
    last_thresh = t_base
    stop_reason = decision.stop_reason or "ALL_SAFE"
    advisory_tp = ""
    prev_noul: float | None = None
    for k in range(1, m + 1):
        op = ops[k - 1]
        if op.verify_mode == "skip":
            k_star = k
            continue
        if cfg.auto_break_fine_insert and op.after_contact and op.intent == "INSERT":
            stop_reason = "POST_CONTACT_VERIFY"
            advisory_tp = (
                "Paused at pre-insert hover after contact so fresh views / "
                "relative_servo_align can verify held alignment."
            )
            break
        if bool(op.kwargs.get("_head_self_occluded", False)):
            k_star = k
            if (
                tails.get(k, 0.0) < (t_post if op.after_contact else t_base)
                or decision.stop_reason in ("COLLISION_RISK", "OCCLUDED_UNCERTAIN", "MISALIGNED")
            ) and "head_t0_self_occlusion_exempt" not in advisory_tp:
                advisory_tp = f"{advisory_tp}; head_t0_self_occlusion_exempt".strip("; ")
            continue
        thresh = t_post if op.after_contact else t_base
        last_thresh = thresh
        tail_k = tails.get(k, 0.0)
        noul_ok = True
        cur_noul: float | None = None
        if check_noul and k in decision.stage_safe_probs:
            cur_noul = float(decision.stage_safe_probs[k])
            noul_ok = cur_noul >= noul_floor
            if (
                noul_ok
                and check_cliff
                and prev_noul is not None
                and (prev_noul - cur_noul) >= cfg.noul_drop_delta
                and cur_noul <= cfg.noul_drop_ceiling
            ):
                noul_ok = False
        if tail_k >= thresh and noul_ok:
            k_star = k
            if cur_noul is not None:
                prev_noul = cur_noul
        else:
            if stop_reason == "ALL_SAFE":
                if op.after_contact:
                    stop_reason = "POST_CONTACT_VERIFY"
                else:
                    stop_reason = "MISALIGNED"
            break

    if k_star == m:
        stop_reason = "ALL_SAFE"

    conf_tp = float(tails.get(k_star, 0.0)) if k_star > 0 else max(0.0, 1.0 - float(tails.get(1, 0.0)))
    return CommitDecision(
        k_star=k_star,
        total_stages=m,
        tail_prob=round(conf_tp, 4),
        threshold_used=round(float(last_thresh), 4),
        stop_reason=stop_reason,
        calibration_ok=True,
        decision=decision,
        advisory=advisory_tp,
    )
