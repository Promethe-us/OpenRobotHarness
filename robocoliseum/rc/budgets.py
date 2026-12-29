"""Season I stage structure and dispatch budgets (genie_sim 3e8c871 / v3.6.0 config).

`B = max(1, (StepOut // 30) * 4 // 5)` per stage (plugins/output_system/policy_budget.py). One accepted
action chunk is one dispatch. Within a stage, N <= B keeps the full score, each extra dispatch costs
2/B, and N >= 1.5*B zeroes the stage. Task names on the wire may carry a suffix (robust variants,
board-specific task ids); `lookup()` matches on the leading task name.
"""

from __future__ import annotations

import re

# task -> [(checker, step_out), ...]
STAGES: dict[str, list[tuple[str, int]]] = {
    "pick_billiards_color": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_block_color": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_block_number": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_block_shape": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_block_size": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_common_sense": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_follow_logic_or": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_object_type": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_specific_object": [("Follow", 200), ("PickUpOnGripper", 200)],
    "straighten_object": [("Follow", 200), ("Upright", 300)],
    "hold_pot": [("", 900), ("", 900)],  # "" = checker class not named in the docs
    "clean_the_desktop": [("Inside", 600), ("Inside", 600), ("PushPull", 600), ("RelativePosition", 600), ("Upright", 300)],
    "open_door": [("PushPull", 450)],
    "place_block_into_box": [("Follow", 200), ("PickUpOnGripper", 200), ("Inside", 400)],
    "pour_workpiece": [("", 900)],
    "scoop_popcorn": [("", 900)],
    "sorting_packages": [("Inside", 600), ("Inside", 300), ("Inside", 900), ("Inside", 900), ("Inside", 900)],
    "sorting_packages_continuous": [("Inside", 6000), ("Inside", 1500), ("Inside", 1500), ("Inside", 1500), ("Inside", 1500)],
    "stock_and_straighten_shelf": [("Follow", 300), ("Follow", 300), ("PickUpOnGripper", 600), ("InBBox", 600), ("Upright", 300)],
    "take_wrong_item_shelf": [("Follow", 300), ("Inside", 400)],
    "pick_object_absolute_position": [("Follow", 200), ("PickUpOnGripper", 200)],
    "pick_object_relative_position": [("Follow", 200), ("PickUpOnGripper", 200)],
    "place_beverage_to_anothers_position": [("", 300), ("", 600)],
    "place_object_relative_position": [("", 300), ("", 600)],
    "sort_cubes_by_size": [("", 1200)],
    "sort_number": [("", 1200)],
    "stack_bowls": [("", 1500)],
    "stack_three_building_blocks": [("", 1500)],
}

CHECK_HZ = 30  # the checker evaluates every 30 steps (1 s at 30 Hz)


def budget_baseline(step_out: int) -> int:
    return max(1, (int(step_out) // CHECK_HZ) * 4 // 5)


def lookup(task_name: str) -> dict | None:
    """`{"task": str, "stages": [(name, step_out)], "budget": [B per stage], "steps": total, "budget_total": int}` or None."""
    if not task_name:
        return None
    for key in sorted(STAGES, key=len, reverse=True):
        if task_name == key or task_name.startswith(key + "_") or task_name.endswith("_" + key) or re.search(rf"(^|_){re.escape(key)}($|_)", task_name):
            stages = STAGES[key]
            return {
                "task": key,
                "stages": stages,
                "budget": [budget_baseline(s) for _, s in stages],
                "steps": sum(s for _, s in stages),
                "budget_total": sum(budget_baseline(s) for _, s in stages),
            }
    return None
