"""eval_log.jsonl: one row per validation step x pass, for every arm (per-skill, D2Skill-style, control).

One implementation serves two producers, so their rows cannot drift apart:
  * the trainer calls write_step_rows() at the end of every validation;
  * `python -m agent_system.memory.eval_log <exp_dir>` rebuilds the file from the episode ledgers of a
    run that was started before the writer existed (same rows, minus the trainer-only `logged` block).

Row fields (names shared with launchers/make_eval_log.py):
  experiment, benchmark, step, split (seen|unseen), skills (with|without), pass_key, success_rate,
  n_episodes, type_success{group: SR}, turns_mean_all / turns_mean_success / turns_mean_fail,
  best_so_far (max success_rate of this pass over this and all earlier steps),
  per_family{group: n, sr, turns_all, turns_success, turns_fail},
  skill_use{task_inj_per_ep, step_inj_per_turn, step_distinct_per_ep, frac_eps_no_task_skill, frac_eps_no_skill,
            sim_mean},
  bank{task_skills, step_skills, ...} (trainer only), logged{...} (the trainer's own scalars for this pass),
  source (trainer|ledger).
"Group" is whatever the benchmark adapter puts in the episode record's task_family (ALFWorld: six task types;
AppWorld: difficulty_1..3 read from the task metadata under $APPWORLD_ROOT). AppWorld rows also carry
  tgc (= success_rate), n_scenarios, n_scenarios_complete (all variants of the scenario are in this pass),
  sgc (scenarios with every variant solved / complete scenarios; None when no scenario is complete),
  eval_set (test_normal | test_challenge | ...), eval_mode (sample = the training-time random validation batch,
  sweep = every task of the split once), when the producer stamps them on the ledger records.
Rows are keyed by (step, pass_key, eval_set, eval_mode); best_so_far runs within (pass_key, eval_set, eval_mode).
Observation only: nothing here feeds back into training.
"""
from collections import Counter
import glob
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ledger phase -> (pass_key = metric prefix without the slash, split, skills)
PASSES: Dict[str, Tuple[str, str, str]] = {
    "val_with_bank": ("val", "seen", "with"),
    "val_scaffold_free": ("val_scaffold_free", "seen", "without"),
    "val_unseen_with_bank": ("val_unseen", "unseen", "with"),
    "val_unseen_scaffold_free": ("val_unseen_scaffold_free", "unseen", "without"),
}
_ENV_LOGGED = False

_GROUP_TO_TYPE = {"pick_and_place_simple": "pick_and_place"}  # env metric key of the ALFWorld family label


def _mean(xs: Iterable[float]) -> Optional[float]:
    xs = list(xs)
    return (sum(xs) / len(xs)) if xs else None


def _r(x: Optional[float], nd: int) -> Optional[float]:
    return None if x is None else round(float(x), nd)


_APPWORLD_META: Dict[str, Optional[str]] = {}
APPWORLD_VARIANTS = 3  # every AppWorld scenario has three task variants: <scenario>_1.._3


def appworld_group(task_id: Optional[str]) -> Optional[str]:
    """difficulty_<d> of an AppWorld task, from <APPWORLD_ROOT>/data/tasks/<id>/ground_truth/metadata.json."""
    if not task_id:
        return None
    tid = str(task_id)
    if tid not in _APPWORLD_META:
        lab = None
        root = os.environ.get("APPWORLD_ROOT")
        if root:
            try:
                with open(os.path.join(root, "data", "tasks", tid, "ground_truth", "metadata.json"), encoding="utf-8") as f:
                    lab = f"difficulty_{int(json.load(f)['difficulty'])}"
            except Exception:
                lab = None
        _APPWORLD_META[tid] = lab
    return _APPWORLD_META[tid]


def scenario_goal_completion(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    """SGC over the scenarios whose variants are ALL present in this pass (a random 56-task validation batch
    contains few complete scenarios; the full test_normal / test_challenge sets contain all of them)."""
    by: Dict[str, Dict[str, bool]] = {}
    for e in eps:
        tid = e.get("task_id")
        if tid and "_" in str(tid):
            by.setdefault(str(tid).rsplit("_", 1)[0], {})[str(tid)] = bool(e["success"])
    complete = [v for v in by.values() if len(v) >= APPWORLD_VARIANTS]
    return {"n_scenarios": len(by), "n_scenarios_complete": len(complete),
            "sgc": _r(sum(1 for v in complete if all(v.values())) / len(complete), 6) if complete else None}


def episode_view(rec: Dict[str, Any], benchmark: str = "alfworld") -> Dict[str, Any]:
    """Normalise one ledger record (per-skill, control or D2Skill-style) to the quantities the row needs."""
    ok = rec.get("success")
    ok = bool(ok) if ok is not None else (float(rec.get("reward") or 0) > 0)
    turns = int(rec.get("n_turns") or 0)
    group = rec.get("task_family")
    if not group and benchmark == "appworld":
        group = appworld_group(rec.get("task_id"))
    if not group:
        try:
            from agent_system.environments.task_family import task_family
            group = task_family(str(rec.get("task") or ""), benchmark)
        except Exception:
            group = None
    task_ids: set = set()
    step_ids: set = set()
    step_turn_sum = 0
    if "skills_by_turn" in rec:  # D2Skill-style ledger
        for t in (rec.get("skills_by_turn") or []):
            task_ids.update(str(x) for x in (t.get("task_skills") or []))
            ss = [str(x) for x in (t.get("step_skills") or [])]
            step_ids.update(ss)
            step_turn_sum += len(ss)
    else:  # per-skill ledger (control arms have neither field)
        for k in (rec.get("skills_injected") or []):
            (task_ids if str(k).startswith("task") else step_ids).add(str(k))
        for t in (rec.get("turn_step_skills") or []):
            step_turn_sum += len(t.get("injected") or [])
    return {"success": ok, "turns": turns, "group": str(group or "unknown"), "task_id": rec.get("task_id"),
            "task_inj": len(task_ids), "step_distinct": len(step_ids), "step_turn_sum": step_turn_sum,
            "sim_n": int(rec.get("sim_n") or 0), "sim_sum": float(rec.get("sim_sum") or 0.0)}


def pass_phase(rec: Dict[str, Any], file_phase: str) -> str:
    """Ledger phase of a record; merged validation stamps the unseen half on the record itself."""
    ph = str(rec.get("phase") or file_phase)
    if rec.get("val_split") == "unseen" and ph.startswith("val_") and not ph.startswith("val_unseen_"):
        ph = "val_unseen_" + ph[len("val_"):]
    return ph


def build_row(experiment: str, benchmark: str, step: int, phase: str, records: List[Dict[str, Any]],
              source: str = "ledger") -> Optional[Dict[str, Any]]:
    if phase not in PASSES or not records:
        return None
    pass_key, split, skills = PASSES[phase]
    eps = [episode_view(r, benchmark) for r in records]
    n = len(eps)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for e in eps:
        groups.setdefault(e["group"], []).append(e)
    per_family = {}
    for g, v in sorted(groups.items()):
        per_family[g] = {"n": len(v), "sr": _r(_mean(1.0 if e["success"] else 0.0 for e in v), 4),
                         "turns_all": _r(_mean(e["turns"] for e in v), 2),
                         "turns_success": _r(_mean(e["turns"] for e in v if e["success"]), 2),
                         "turns_fail": _r(_mean(e["turns"] for e in v if not e["success"]), 2)}
    total_turns = sum(e["turns"] for e in eps)
    sim_n = sum(e["sim_n"] for e in eps)
    skill_use = {"task_inj_per_ep": _r(_mean(e["task_inj"] for e in eps), 3),
                 "step_inj_per_turn": _r(sum(e["step_turn_sum"] for e in eps) / total_turns, 4) if total_turns else None,
                 "step_distinct_per_ep": _r(_mean(e["step_distinct"] for e in eps), 3),
                 "frac_eps_no_task_skill": _r(sum(1 for e in eps if e["task_inj"] == 0) / n, 4),
                 "frac_eps_no_skill": _r(sum(1 for e in eps if e["task_inj"] == 0 and e["step_distinct"] == 0) / n, 4),
                 "sim_mean": _r(sum(e["sim_sum"] for e in eps) / sim_n, 4) if sim_n else None}
    extra: Dict[str, Any] = {}
    if benchmark == "appworld":
        extra = {"tgc": _r(_mean(1.0 if e["success"] else 0.0 for e in eps), 6), **scenario_goal_completion(eps)}
    for fld in ("eval_set", "eval_mode"):  # stamped on the ledger records by the producer, when it knows them
        vals = {str(r.get(fld)) for r in records if r.get(fld)}
        if len(vals) == 1:
            extra[fld] = vals.pop()
    # SEGMENT IDENTITY (internal review).
    # A restart under a different `history_length` produces rows that are indistinguishable
    # from the old ones: same experiment, same step numbering, different measurement
    # condition. "Best over the whole run" would then take a max across two conditions and
    # the trailing-5 mean would average across them, and nothing would warn. Two fields are
    # needed, not one -- `history_length` alone cannot separate two restarts at the same
    # value, and `run_id` alone cannot separate a knob change that kept the job alive.
    #
    # Both come from the environment rather than a new parameter threaded through every
    # caller, and the launcher exports CAPEVOLVE_HISTORY_LENGTH from the SAME expression it
    # gives Hydra, so the stamped value and the value in force cannot drift. `None` when
    # unset is deliberate: a missing field is a known gap the consumer gates on, whereas a
    # default would be a number nobody measured.
    _hl = os.environ.get("CAPEVOLVE_HISTORY_LENGTH")
    extra["history_length"] = int(_hl) if (_hl or "").strip().lstrip("-").isdigit() else None
    extra["run_id"] = os.environ.get("SLURM_JOB_ID") or None
    # Third field, and the one that closes the gap the other two leave: a supervisor can
    # restart an experiment INSIDE one Slurm job, so two attempts share run_id. gem_v6_2
    # step 45 was validated by attempt 8 and again by attempt 9 and both blocks landed in
    # one ledger; the published value could be confirmed but not attributed, which forced a
    # reviewer to accept my correction rather than verify it (internal review).
    extra["supervisor_attempt"] = os.environ.get("CAPEVOLVE_SUPERVISOR_ATTEMPT") or None
    # OBSERVATION POINT ON THE CONSUMER SIDE (2026-09-21 23:2x). The env-sourced fields above
    # have been `null` in every row ever written, which is indistinguishable from "nobody
    # exports them" and from "the value did not survive the chain into this process".
    # Printing what THIS process sees decides which, on the next attempt. Once per process.
    global _ENV_LOGGED
    if not _ENV_LOGGED:
        _ENV_LOGGED = True
        print("[lineage] eval_log row writer sees: "
              f"CAPEVOLVE_SUPERVISOR_ATTEMPT={os.environ.get('CAPEVOLVE_SUPERVISOR_ATTEMPT')!r} "
              f"CAPEVOLVE_HISTORY_LENGTH={os.environ.get('CAPEVOLVE_HISTORY_LENGTH')!r} "
              f"SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')!r} pid={os.getpid()}", flush=True)
    return {**_row_core(experiment, benchmark, step, split, skills, pass_key, eps, per_family, skill_use, source), **extra}


def _row_core(experiment, benchmark, step, split, skills, pass_key, eps, per_family, skill_use, source):
    n = len(eps)
    return {"experiment": experiment, "benchmark": benchmark, "step": int(step), "split": split, "skills": skills,
            "pass_key": pass_key, "success_rate": _r(_mean(1.0 if e["success"] else 0.0 for e in eps), 6),
            "n_episodes": n,
            "type_success": {_GROUP_TO_TYPE.get(g, g): v["sr"] for g, v in per_family.items()},
            "turns_mean_all": _r(_mean(e["turns"] for e in eps), 2),
            "turns_mean_success": _r(_mean(e["turns"] for e in eps if e["success"]), 2),
            "turns_mean_fail": _r(_mean(e["turns"] for e in eps if not e["success"]), 2),
            "best_so_far": None, "per_family": per_family, "skill_use": skill_use, "source": source}


_SKILL_KEYS = ("skills_injected", "turn_step_skills", "skills_by_turn")


def _has_skill_info(recs: List[Dict[str, Any]]) -> bool:
    return any(k in r for r in recs for k in _SKILL_KEYS)


def _read_dir(exp_dir: str, sub: str, step: int) -> Dict[str, List[Dict[str, Any]]]:
    got: Dict[str, List[Dict[str, Any]]] = {}
    for f in sorted(glob.glob(os.path.join(exp_dir, sub, f"val*_step{int(step)}.jsonl"))):
        file_phase = os.path.basename(f)[:-len(".jsonl")].rsplit("_step", 1)[0]
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                got.setdefault(pass_phase(rec, file_phase), []).append(rec)
    return got


def _phase_step_counts(exp_dir: str, sub: str) -> Dict[str, Dict[int, int]]:
    """{pass: {step: number of episodes recorded}} measured on the records themselves.

    It cannot be read off a file's line count: under merged validation one file (val_with_bank_step{N}.jsonl) holds
    both halves, 128 seen + 128 unseen, and the unseen pass has no file of its own.
    """
    out: Dict[str, Dict[int, int]] = {}
    for f in glob.glob(os.path.join(exp_dir, sub, "val*_step*.jsonl")):
        m = re.search(r"_step(\d+)\.jsonl$", f)
        if not m:
            continue
        step = int(m.group(1))
        file_phase = os.path.basename(f)[:-len(".jsonl")].rsplit("_step", 1)[0]
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        ph = pass_phase(json.loads(line), file_phase)
                        out.setdefault(ph, {})[step] = out.setdefault(ph, {}).get(step, 0) + 1
        except (OSError, ValueError):
            continue
    return out


def _repeat_unit(counts: Dict[int, int], step: int, expected: Optional[int] = None) -> Optional[int]:
    """How many episodes one validation of this pass holds, if this step clearly contains several of them.

    A step counts as repeated only with corroboration: its record count must be an exact multiple (>= 2) of a count
    observed at a DIFFERENT step of the same pass, and that unit must be a plausible validation (>= 2 episodes).
    When the trainer's own per-validation count (`expected`) is known it is used directly (0027). Otherwise a step counts
    as repeated only with corroboration from other steps: among the corroborating units the one most other steps agree
    on wins (smaller on a tie). Without corroboration nothing is trimmed, so an unusual run is left alone rather than
    silently cut.
    """
    here = counts.get(step)
    if not here:
        return None
    if expected is not None and int(expected) >= 2:
        # The trainer knows how many episodes ONE validation of this pass holds (its own metric, e.g. val/n_episodes);
        # with it there is nothing to infer: trim to that unit when the step holds several, never guess otherwise.
        expected = int(expected)
        return expected if (here % expected == 0 and here // expected >= 2) else None
    units = [c for s, c in counts.items() if s != step and c >= 2 and here % c == 0 and here // c >= 2]
    if not units:
        return None
    # The unit most steps agree on, smaller on a tie (0027, internal 2026-09-20): `max` mis-cut a run whose OTHER steps were
    # themselves doubled (v6_2_sft s80 = 512 made s90's 1024 look like two blocks of 512, averaging two validations);
    # `min` would let a 64-record crash remnant cut a 512-record step down to its last 64 episodes.
    freq = Counter(units)
    return min(freq, key=lambda c: (-freq[c], c))


def _trim_repeated(exp_dir: str, sub: str, got: Dict[str, List[Dict[str, Any]]], step: int,
                   expected: Optional[Dict[str, int]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """A step validated twice (resume, or a run extended past its budget) appends a SECOND block of episodes to the
    same ledger file, and averaging both blocks silently produces a number that belongs to neither validation
    (seen in v5's s160: 256 episodes = the original run plus the extension, .832 instead of the run's .797).
    Which block is the right one depends on WHY the step was validated twice, and the ledger does not record that:
      * a crash and resume re-ran those steps -> the LAST block is the run's actual trajectory (default);
      * a run extended past its budget re-validated an earlier step with the same checkpoint -> the FIRST block
        belongs to the run as defined, the later one to the (usually discarded) extension. v5 is this case: its
        s160 exists twice, .797 for the 160-step run and .867 for the extension, from the same weights.
    Set the policy per experiment with a file `EVAL_LOG_REPEAT` in the experiment directory containing `first`
    or `last`, or globally with the environment variable EVAL_LOG_REPEAT. Default: last."""
    policy = "last"
    try:
        with open(os.path.join(exp_dir, "EVAL_LOG_REPEAT"), encoding="utf-8") as fh:
            policy = fh.read().strip().lower() or "last"
    except OSError:
        policy = os.environ.get("EVAL_LOG_REPEAT", "last").strip().lower()
    if policy not in ("first", "last"):
        policy = "last"
    counts = _phase_step_counts(exp_dir, sub)
    out = {}
    for ph, recs in got.items():
        n = _repeat_unit(counts.get(ph, {}), step, (expected or {}).get(ph))
        if n and len(recs) > n and len(recs) % n == 0:
            src = "trainer count" if (expected or {}).get(ph) else "corroborated by other steps"
            print(f"[EvalLog] step {step} {ph}: {len(recs)} episodes = {len(recs) // n} validations of {n} ({src}); "
                  f"keeping the {policy} one (policy EVAL_LOG_REPEAT={policy})")
            recs = recs[:n] if policy == "first" else recs[-n:]
        out[ph] = recs
    return out


def read_step_records(exp_dir: str, step: int, expected: Optional[Dict[str, int]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """All validation ledger records of one step, grouped by pass phase.

    Both ledgers can exist for the same run, and they do not carry the same information:
      episode_ledger/          per-skill arms: the skills actually INJECTED per episode (coin-gated) -> use it;
                               group-A/B (D2Skill) and control arms: the minimal records, NO skill fields.
      episode_ledger_d2skill/  every arm with lifecycle logging: the skills SHOWN per turn (retrieval output).
    So per phase prefer episode_ledger/ only when its records carry skill information; otherwise fall back to the
    D2Skill-style ledger, which is the only skill-bearing source for the baseline arms. Picking the wrong one
    silently reports 'no skills used' for a run that injects skills on every episode."""
    primary = _trim_repeated(exp_dir, "episode_ledger", _read_dir(exp_dir, "episode_ledger", step), step, expected)
    fallback = _trim_repeated(exp_dir, "episode_ledger_d2skill", _read_dir(exp_dir, "episode_ledger_d2skill", step), step, expected)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for ph in set(primary) | set(fallback):
        p, f = primary.get(ph), fallback.get(ph)
        out[ph] = p if (p and (_has_skill_info(p) or not f)) else (f or p)
    return out


def stale_above(exp_dir: str) -> Optional[int]:
    """Steps above this one belong to a segment that was rolled back (the run resumed from an earlier checkpoint)
    and have not been re-validated yet. Set by a file `EVAL_LOG_STALE_ABOVE` in the experiment directory holding
    the resume step; delete it once the re-run has passed those steps (their new blocks then supersede the old
    ones through EVAL_LOG_REPEAT). Without it, a rolled-back validation can still win a "best" cell."""
    try:
        with open(os.path.join(exp_dir, "EVAL_LOG_STALE_ABOVE"), encoding="utf-8") as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


def _load(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def merge_rows(path: str, new_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Replace rows of the same (step, pass_key) (a resumed run validates its restart step again), recompute
    best_so_far over the whole file, rewrite atomically."""
    def _series(r):
        return (r.get("pass_key"), r.get("eval_set"), r.get("eval_mode"))
    keep = {(r["step"],) + _series(r) for r in new_rows}
    rows = [r for r in _load(path) if ((r.get("step"),) + _series(r)) not in keep] + list(new_rows)
    order = {v[0]: i for i, v in enumerate(PASSES.values())}
    rows.sort(key=lambda r: (int(r["step"]), str(r.get("eval_set") or ""), str(r.get("eval_mode") or ""), order.get(r["pass_key"], 99)))
    best: Dict[Any, float] = {}
    for r in rows:
        sr = r.get("success_rate")
        if sr is not None:
            best[_series(r)] = max(best.get(_series(r), -1.0), float(sr))
        r["best_so_far"] = best.get(_series(r))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return rows


def _drop_stale(exp_dir: str, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cut = stale_above(exp_dir)
    if cut is None:
        return rows
    keep = [r for r in rows if int(r.get("step", 0)) <= cut]
    if len(keep) != len(rows):
        print(f"[EvalLog] EVAL_LOG_STALE_ABOVE={cut}: dropping {len(rows) - len(keep)} row(s) from the rolled-back segment")
    return keep


def write_step_rows(exp_dir: str, experiment: str, benchmark: str, step: int,
                    fallback: Optional[Dict[str, List[Dict[str, Any]]]] = None,
                    metrics: Optional[Dict[str, Any]] = None, bank: Optional[Dict[str, Any]] = None,
                    source: str = "trainer") -> List[Dict[str, Any]]:
    """Rows of one validation step. `fallback` = {phase: minimal records (success, n_turns, task_family)} kept in
    memory by the trainer, used for passes whose ledger is switched off."""
    # The trainer's own per-pass episode count (metric `<pass_key>/n_episodes`), when present, fixes the size of one
    # validation for the repeated-validation trim (0027); the offline CLI has no metrics and falls back to corroboration.
    expected = {}
    for ph, (pk, _, _) in PASSES.items():
        v = (metrics or {}).get(pk + "/n_episodes")
        if isinstance(v, (int, float)) and int(v) >= 2:
            expected[ph] = int(v)
    by_phase = read_step_records(exp_dir, step, expected or None)
    for ph, recs in (fallback or {}).items():
        if recs and not by_phase.get(ph):
            by_phase[ph] = recs
    rows = []
    for phase in PASSES:
        row = build_row(experiment, benchmark, step, phase, by_phase.get(phase) or [], source=source)
        if row is None:
            continue
        if metrics:
            pre = row["pass_key"] + "/"
            row["logged"] = {k[len(pre):]: (float(v) if isinstance(v, (int, float)) else v)
                             for k, v in metrics.items() if isinstance(k, str) and k.startswith(pre)
                             and isinstance(v, (int, float, str, bool))}
        if bank:
            row["bank"] = bank
        rows.append(row)
    rows = _drop_stale(exp_dir, rows)
    if rows:
        merge_rows(os.path.join(exp_dir, "eval_log.jsonl"), rows)
    return rows


def backfill(exp_dir: str, experiment: Optional[str] = None, benchmark: str = "alfworld") -> int:
    steps = set()
    for sub in ("episode_ledger", "episode_ledger_d2skill"):
        for f in glob.glob(os.path.join(exp_dir, sub, "val*_step*.jsonl")):
            m = re.search(r"_step(\d+)\.jsonl$", f)
            if m:
                steps.add(int(m.group(1)))
    name = experiment or os.path.basename(exp_dir.rstrip("/"))
    cut = stale_above(exp_dir)
    n = 0
    for s in sorted(steps):
        if cut is not None and s > cut:
            continue
        n += len(write_step_rows(exp_dir, name, benchmark, s, source="ledger"))
    if cut is not None:
        path = os.path.join(exp_dir, "eval_log.jsonl")
        kept = _drop_stale(exp_dir, _load(path))
        if kept:
            merge_rows(path, [])          # rewrite in order / recompute best_so_far
            with open(path, "w", encoding="utf-8") as f:
                for r in kept:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            merge_rows(path, [])
    return n


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Rebuild <exp_dir>/eval_log.jsonl from the episode ledgers, or merge eval logs "
                                             "(offline full-split evaluations) into a run's eval_log.jsonl.")
    ap.add_argument("exp_dir", nargs="?")
    ap.add_argument("--name")
    ap.add_argument("--benchmark", default="alfworld")
    ap.add_argument("--merge", nargs="+", metavar="EVAL_LOG", help="eval_log.jsonl files whose rows are added to --into")
    ap.add_argument("--into", metavar="EVAL_LOG")
    a = ap.parse_args()
    if a.merge:
        if not a.into:
            ap.error("--merge needs --into")
        new = [r for f in a.merge for r in _load(f)]
        print(f"{a.into}: {len(new)} rows merged, {len(merge_rows(a.into, new))} rows in total")
    elif a.exp_dir:
        print(f"{a.exp_dir}: {backfill(a.exp_dir, a.name, a.benchmark)} rows -> {os.path.join(a.exp_dir, 'eval_log.jsonl')}")
    else:
        ap.error("give an experiment directory or --merge ... --into ...")
    sys.exit(0)
