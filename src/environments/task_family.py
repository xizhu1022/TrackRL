"""Task family: a benchmark-provided grouping of tasks used to restrict task-level
skill retrieval.

The framework only needs a function text -> family label (or None). Each
benchmark supplies its own; ALFWorld's six task types are recoverable from the
task sentence alone (checked against the gamefile type on 6400 v2 episodes:
100% agreement), so no extra metadata has to travel through reflection.
"""
import re
from typing import Optional


def alfworld_family(task_text: str) -> Optional[str]:
    t = (task_text or "").lower()
    if not t.strip():
        return None
    if re.search(r"\btwo\b", t):
        return "pick_two_obj_and_place"
    if "clean" in t:
        return "pick_clean_then_place_in_recep"
    if "heat" in t or "hot " in t:
        return "pick_heat_then_place_in_recep"
    if "cool" in t or "cold " in t:
        return "pick_cool_then_place_in_recep"
    if "look at" in t or "examine" in t:
        return "look_at_obj_in_light"
    return "pick_and_place_simple"


def task_family(task_text: str, mode: str = "none") -> Optional[str]:
    """Return the family label for a task description under `mode`, or None."""
    mode = (mode or "none").lower()
    if mode == "alfworld":
        return alfworld_family(task_text)
    return None


def family_of_skill(skill: dict, mode: str = "none") -> Optional[str]:
    """Family recorded on a skill, falling back to its retrieval key's task part."""
    fam = skill.get("family")
    if fam:
        return fam
    ro = (skill.get("retrieval_obs") or "")
    task_part = ro.split("\n\nCurrent observation:", 1)[0]
    return task_family(task_part, mode)


def family_cfg(config) -> dict:
    """Read task-family settings from management; {} when filtering is off."""
    som = (config.env.get("skills_only_memory") or {}) if hasattr(config, "env") else {}
    mgr = (som.get("management") or {}) if som else {}
    if not mgr.get("task_family_filter", False):
        return {}
    return {
        "mode": str(mgr.get("task_family_mode", "none")),
        "fill": bool(mgr.get("task_family_fill", False)),
        "fetch_k": int(mgr.get("task_family_fetch_k", 50)),
    }
