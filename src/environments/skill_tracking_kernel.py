"""Skill-tracking kernel: the benchmark-independent part of the v6.2 environment manager.

Extracted verbatim (2026-09-20) from AlfWorldEnvironmentManager in this file's sibling env_manager.py so that a second
benchmark (AppWorld) runs the SAME implementation instead of a copy. The kernel mutates the manager object passed as
`mgr` exactly as the inline code mutated `self`; the trainer's attribute contract is unchanged (it sets
ledger_global_step / ledger_phase / force_no_skills / val_rollout_always_skills / val_split_of_env on the manager and
reads _psi.records, with_skills_mask, retrieved_memories, retrieval_memory).

What a benchmark adapter must provide before calling the kernel:
  - mgr.tasks            : short task descriptions (task-level retrieval keys), one per episode
  - the step query texts : f"{task}\n\nCurrent observation: {obs}" (observation capped by the adapter)
  - gamefile             : benchmark task identifiers for the ledger (None when the benchmark has none)
  - prompt rendering     : the adapter puts mgr.retrieval_memory.format_for_prompt(mgr.retrieved_memories[i]) into its
                           own prompt/conversation, within its own length budget
  - task family          : management.task_family_mode ('alfworld' rules, or 'none')
The AlfWorld manager keeps its inline copy this round (running experiments are not touched); the equivalence of the two
is checked by tests_appworld/test_kernel_equivalence.py and by ledger replay.
"""
from typing import List, Optional
import numpy as np
from agent_system.environments.per_skill_injection import PerSkillInjector, base_episode_records, per_skill_cfg
from agent_system.environments.skill_rerank import SkillReranker, Eq6Reranker, rerank_cfg
from agent_system.environments.task_family import task_family, family_of_skill, family_cfg


def compute_with_skills_ab_mask(mgr, batch_size: int):
    """Same as env_manager.compute_with_skills_ab_mask (imported lazily to avoid a circular import)."""
    from agent_system.environments.env_manager import compute_with_skills_ab_mask as _f
    return _f(mgr, batch_size)


def init_skill_memory(mgr, config, label: str = "SkillKernel"):
    """Build mgr.retrieval_memory / mgr.retrieved_memories from the config (verbatim from the AlfWorld manager)."""
    # Add retrieval memory or skills-only memory if configured
    if config.env.get('use_skills_only_memory', False):
        from agent_system.memory import SkillsOnlyMemory
        som_cfg = config.env.skills_only_memory
        load_initial = som_cfg.get('load_initial_skills', True)
        skills_path = som_cfg.get('skills_json_path')
        if not skills_path or (isinstance(skills_path, str) and not skills_path.strip()):
            load_initial = False
            skills_path = None
        elif not load_initial:
            skills_path = None
        _mgr = (som_cfg.get("management") or {}) if som_cfg.get("enable_dynamic_management", False) else {}
        mgr.retrieval_memory = SkillsOnlyMemory(
            skills_json_path=skills_path,
            retrieval_mode=som_cfg.get('retrieval_mode', 'template'),
            embedding_model_path=som_cfg.get('embedding_model_path', None),
            task_specific_top_k=som_cfg.get('task_specific_top_k', None),
            device=som_cfg.get('device', None),
            skill_retrieval_service_url=som_cfg.get('skill_retrieval_service_url', None),
            skill_text_for_retrieval=som_cfg.get('skill_text_for_retrieval', 'full'),
            load_initial_skills=load_initial,
            similarity_threshold=som_cfg.get('similarity_threshold'),
            skill_retrieval_timeout=som_cfg.get('skill_retrieval_timeout', 60),
            retrieval_top_2k=_mgr.get('retrieval_top_2k'),
            retrieval_alpha=_mgr.get('retrieval_alpha'),
            retrieval_ucb_c=_mgr.get('retrieval_ucb_c', 0.5),
            eviction_enabled=_mgr.get('eviction_enabled', False),
        )
        mgr.retrieved_memories = None
        print(f"[{label}] Skills-only memory enabled " f"(mode={som_cfg.get('retrieval_mode', 'template')})")
    elif config.env.get('use_retrieval_memory', False):
        from agent_system.memory import RetrievalMemory
        mgr.retrieval_memory = RetrievalMemory(
            memory_json_path=config.env.retrieval_memory.json_path,
            embedding_model_name=config.env.retrieval_memory.get('embedding_model', 'Qwen/Qwen3-Embedding-0.6B'),
            device=config.env.retrieval_memory.get('device', 'cuda'),
            skills_json_path=config.env.retrieval_memory.get('skills_json_path', None)
        )
        mgr.retrieved_memories = None  # Store retrieved memories per episode
        print(f"[{label}] Retrieval memory enabled")
    else:
        mgr.retrieval_memory = None
        mgr.retrieved_memories = None   # the AlfWorld manager leaves this unset without a bank; adapters need it defined



def kernel_reset(mgr, text_obs: List[str], gamefile=None):
    """Everything the AlfWorld manager does in reset() after the tasks are known and before the prompt is rendered:
    A/B mask, reranker, per-skill injector + ledger records, family stamps, validation split labels, task-level retrieval
    with family filter and rerank, scaffold-free handling, injection coins. Sets mgr.retrieved_memories / with_skills_mask."""
    mgr.gamefile = gamefile
    batch_size = len(text_obs)
    mgr.with_skills_mask = compute_with_skills_ab_mask(mgr, batch_size)

    # Per-skill randomized injection (TrackRL estimator swap): one coin per
    # (episode, skill) instead of the group-level A/B split. Validation managers
    # (val_rollout_always_skills) record the ledger with prob 1.0 (inject all);
    # force_no_skills (scaffold-free evaluation) records with prob 0.0.
    mgr._psi = None
    mgr._ps_turn = 0
    # v3 rerank: reorder the retrieval shortlist by similarity + utility
    # before the injection coin. Fresh
    # instance per batch so the change-rate counters are per-step.
    mgr._reranker = None
    mgr._rr_pending = {}
    _rr = rerank_cfg(mgr.config)
    if _rr and not getattr(mgr, 'force_no_skills', False):
        _mode = _rr.pop('mode', 'v3')
        if _mode == 'eq6':
            _mem = mgr.retrieval_memory

            def _client_lookup(pool, _mem=_mem):
                items = (_mem.skills.get('task_skills' if pool == 'task' else 'step_skills', [])
                         if _mem is not None else [])
                by_id = {sk.get('skill_id'): sk for sk in items if sk.get('skill_id')}
                total = sum(int(sk.get('retrieval_count', 0) or 0) for sk in items)
                return by_id, total

            mgr._reranker = Eq6Reranker(_client_lookup, **_rr)
        else:
            mgr._reranker = SkillReranker(**_rr)
    _ps = per_skill_cfg(mgr.config)
    # Control arms (no per-skill injector) still get the minimal records, so
    # their episodes can be paired with the skill arm's episodes by step.
    mgr._base_records = base_episode_records(
        batch_size, mgr.tasks, getattr(mgr, 'gamefile', None),
        int(getattr(mgr, 'ledger_global_step', 0)),
        str(getattr(mgr, 'ledger_phase', 'train')),
        int(getattr(mgr.config.env.rollout, 'n', 0) or 0) or 1,
    ) if not _ps else None
    if _ps:
        _prob = _ps['inject_prob']
        if getattr(mgr, 'val_rollout_always_skills', False):
            _prob = 1.0
        if getattr(mgr, 'force_no_skills', False):
            _prob = 0.0
        mgr._psi = PerSkillInjector(_prob, _ps['master_seed'],
                                     fixed_prob=_ps.get('fixed_prob', False),
                                     step_none_per_group=_ps.get('step_none_per_group', 0),
                                     task_none_per_group=_ps.get('task_none_per_group', 0))
        _rn = int(getattr(mgr.config.env.rollout, 'n', 0) or 0) or 1
        mgr._psi.begin_batch(
            batch_size, mgr.tasks, getattr(mgr, 'gamefile', None),
            int(getattr(mgr, 'ledger_global_step', 0)),
            str(getattr(mgr, 'ledger_phase', 'train')),
            _rn,
        )
        mgr.with_skills_mask = None  # the group A/B mask is unused in per_skill mode

    # Task family on EVERY episode record (from the task text), independent of whether
    # family-restricted retrieval runs: scaffold-free passes skip retrieval, and control
    # arms have no injector, yet their ledgers need the family for per-type analysis.
    _fam_mode = ((mgr.config.env.get('skills_only_memory') or {}).get('management') or {}).get('task_family_mode') \
        if mgr.config.env.get('use_skills_only_memory', False) else None
    if _fam_mode and str(_fam_mode).lower() != 'none':
        _recs = mgr._psi.records if getattr(mgr, '_psi', None) is not None else (mgr._base_records or [])
        for _i, _rec in enumerate(_recs):
            if _rec.get('task_family') is None:
                try:
                    _rec['task_family'] = task_family(mgr.tasks[_i] if _i < len(mgr.tasks) else '', str(_fam_mode))
                except Exception:
                    pass

    # v6-merged validation: stamp each record with its split and give the unseen half its own
    # ledger phase label (val_unseen_with_bank / val_unseen_scaffold_free), so ledgers stay
    # identical to the separate-pass layout.
    _splits = getattr(mgr, 'val_split_of_env', None)
    if _splits:
        _recs = mgr._psi.records if getattr(mgr, '_psi', None) is not None else (mgr._base_records or [])
        for _i, _rec in enumerate(_recs):
            if _i < len(_splits):
                _rec['val_split'] = _splits[_i]
                _ph = str(_rec.get('phase', ''))
                if _splits[_i] == 'unseen' and _ph.startswith('val_') and not _ph.startswith('val_unseen_'):
                    _rec['phase'] = 'val_unseen_' + _ph[len('val_'):]

    if mgr.retrieval_memory is not None and not getattr(mgr, 'force_no_skills', False):
        if mgr.config.env.get('use_skills_only_memory', False):
            mem_config = mgr.config.env.skills_only_memory
            top_k_task = mem_config.get('top_k_task', mem_config.get('top_k', 1))
            mode = (mem_config.get('skill_gen_mode') or 'task_step').lower().strip()
            if mode not in ("task_only", "step_only", "task_step"):
                mode = "task_step"
            if mode == 'step_only':
                mgr.retrieved_memories = [{'task_skills': [], 'step_skills': [], 'query_text': ''} for _ in range(batch_size)]
            elif hasattr(mgr.retrieval_memory, 'retrieve_task_skills_batch') and mgr.tasks and mode in ('task_only', 'task_step'):
                _rr = getattr(mgr, '_reranker', None)
                _req_k = _rr.pool_size if _rr is not None else top_k_task
                _fam = family_cfg(mgr.config)
                if _fam:
                    # v5: fetch a deeper list, keep only skills of the episode's task
                    # family, then cut back to the rerank pool size (list is similarity-sorted).
                    _req_k = max(_req_k, int(_fam['fetch_k']))
                task_res = mgr.retrieval_memory.retrieve_task_skills_batch(mgr.tasks, top_k=_req_k)
                mgr.retrieved_memories = [
                    {'task_skills': r['task_skills'], 'step_skills': [], 'query_text': r.get('query_text', mgr.tasks[i] if i < len(mgr.tasks) else '')}
                    for i, r in enumerate(task_res)
                ]
                if _fam:
                    _pool_k = _rr.pool_size if _rr is not None else top_k_task
                    for i, mem in enumerate(mgr.retrieved_memories):
                        fam_i = task_family(mgr.tasks[i] if i < len(mgr.tasks) else '', _fam['mode'])
                        cands = mem.get('task_skills', []) or []
                        if fam_i is None:
                            same = cands  # family undefined for this benchmark/episode: no filtering
                        else:
                            same = [sk for sk in cands if family_of_skill(sk, _fam['mode']) == fam_i]
                            if _fam['fill'] and len(same) < top_k_task:
                                same = same + [sk for sk in cands if sk not in same][:top_k_task - len(same)]
                        mem['task_skills'] = same[:_pool_k]
                        mem['task_family'] = fam_i
                if _rr is not None:
                    for i, mem in enumerate(mgr.retrieved_memories):
                        sel, meta = _rr.rerank(mem.get('task_skills', []) or [], top_k_task, pool='task')
                        mem['task_skills'] = sel
                        if meta is not None:
                            mgr._rr_pending[('task', i)] = meta
                if mgr.with_skills_mask is not None:
                    for i in range(batch_size):
                        if not mgr.with_skills_mask[i]:
                            mgr.retrieved_memories[i] = {'task_skills': [], 'step_skills': [], 'query_text': mgr.tasks[i] if i < len(mgr.tasks) else ''}
            else:
                if not mgr.tasks and batch_size > 0:
                    import sys
                    print(f"[AlfWorldEnv] Skipping retrieval: tasks empty (batch_size={batch_size}). Check extract_task / obs format.", file=sys.stderr, flush=True)
                mgr.retrieved_memories = [{'task_skills': [], 'step_skills': [], 'query_text': ''} for _ in range(batch_size)]
        else:
            mem_config = mgr.config.env.retrieval_memory
            if hasattr(mgr.retrieval_memory, 'retrieve_batch') and mgr.tasks:
                mgr.retrieved_memories = mgr.retrieval_memory.retrieve_batch(
                    mgr.tasks,
                    top_k=mem_config.get('top_k', 1),
                    similarity_threshold=mem_config.get('similarity_threshold', 0.7),
                    max_tokens=mem_config.get('max_tokens', 2000),
                    include_examples=mem_config.get('include_examples', False),
                )
            else:
                mgr.retrieved_memories = [
                    mgr.retrieval_memory.retrieve(
                        task_description=task,
                        top_k=mem_config.get('top_k', 1),
                        similarity_threshold=mem_config.get('similarity_threshold', 0.7),
                        max_tokens=mem_config.get('max_tokens', 2000),
                        include_examples=mem_config.get('include_examples', False)
                    )
                    for task in mgr.tasks
                ]

    if getattr(mgr, 'force_no_skills', False) and mgr.config.env.get('use_skills_only_memory', False):
        # Scaffold-free evaluation: no retrieval, no injection.
        mgr.retrieved_memories = [
            {'task_skills': [], 'step_skills': [], 'query_text': mgr.tasks[i] if i < len(mgr.tasks) else ''}
            for i in range(batch_size)
        ]
    if mgr._psi is not None and mgr.retrieved_memories is not None \
            and mgr.config.env.get('use_skills_only_memory', False):
        for i in range(min(batch_size, len(mgr.retrieved_memories))):
            mem = mgr.retrieved_memories[i]
            _m = mgr._rr_pending.pop(('task', i), None)
            if _m is not None:
                mgr._psi.note_rerank(i, 'task', 0, _m)
            mem['task_skills'] = mgr._psi.filter_pool(i, mem.get('task_skills', []) or [], 'task', 0)
            if i < len(mgr._psi.records) and mem.get('task_family') is not None:
                mgr._psi.records[i]['task_family'] = mem.get('task_family')
            try:
                mgr._psi.note_block_chars(i, len(mgr.retrieval_memory.format_for_prompt(mem)))
            except Exception:
                pass
        # Mask only meaningful for TRAIN batches. Validation managers must keep
        # None (original behavior): a mask there creates success_rate_skill/origin
        # metrics whose empty-subset NaN breaks the val consistency assert
        # (NaN != NaN).
        if not getattr(mgr, 'val_rollout_always_skills', False) and not getattr(mgr, 'force_no_skills', False):
            mgr.with_skills_mask = np.asarray(mgr._psi.any_injected_mask(), dtype=bool)



def kernel_step(mgr, text_obs: List[str], dones, query_texts: Optional[List[str]] = None):
    """Everything the AlfWorld manager does in step() between the environment step and the prompt rendering:
    step-level retrieval by skill_gen_mode (with the similarity floor, rerank and A/B mask), injector bookkeeping
    (mark_done, per-turn coins, block chars). Returns the query_texts used (built here when the adapter passes None)."""
    if query_texts is None and text_obs and mgr.tasks:
        # adapter passed no query: same construction as the AlfWorld manager (uncapped observation)
        query_texts = [
            f"{mgr.tasks[i]}\n\nCurrent observation: {text_obs[i]}"
            for i in range(len(text_obs))
        ]
    if (mgr.retrieval_memory is not None and mgr.config.env.get('use_skills_only_memory', False)
            and not getattr(mgr, 'force_no_skills', False)):
        mem_config = mgr.config.env.skills_only_memory
        top_k_step = mem_config.get('top_k_step', mem_config.get('top_k', 1))
        mode = (mem_config.get('skill_gen_mode') or 'task_step').lower().strip()
        if mode not in ("task_only", "step_only", "task_step"):
            mode = "task_step"
        if mgr.tasks and query_texts:
            if mode == 'task_only':
                # task_skills unchanged within episode: keep from reset, no re-retrieve
                if mgr.retrieved_memories is None or len(mgr.retrieved_memories) != len(mgr.tasks):
                    mgr.retrieved_memories = [{'task_skills': [], 'step_skills': [], 'query_text': mgr.tasks[i] if i < len(mgr.tasks) else ''} for i in range(len(mgr.tasks))]
                else:
                    for i in range(len(mgr.tasks)):
                        mgr.retrieved_memories[i]['query_text'] = mgr.tasks[i] if i < len(mgr.tasks) else ''
            elif mode == 'step_only' and hasattr(mgr.retrieval_memory, 'retrieve_step_skills_batch'):
                _rr = getattr(mgr, '_reranker', None)
                _req_k = _rr.pool_size if _rr is not None else top_k_step
                step_res = mgr.retrieval_memory.retrieve_step_skills_batch(query_texts, top_k=_req_k)
                step_res = apply_step_threshold(mgr, step_res)
                mgr.retrieved_memories = [
                    {'task_skills': [], 'step_skills': r['step_skills'], 'query_text': r.get('query_text', '')}
                    for r in step_res
                ]
                if _rr is not None:
                    for i, mem in enumerate(mgr.retrieved_memories):
                        sel, meta = _rr.rerank(mem.get('step_skills', []) or [], top_k_step, pool='step')
                        mem['step_skills'] = sel
                        if meta is not None:
                            mgr._rr_pending[('step', i)] = meta
                # group_ab only: in per_skill mode with_skills_mask means "episode had >= 1
                # injected skill so far" (metrics / reflection), and must not gate step
                # retrieval -- otherwise episodes whose task-skill coins all came up tails
                # (or with no task candidates) never see a step skill.
                if getattr(mgr, '_psi', None) is None and getattr(mgr, 'with_skills_mask', None) is not None:
                    for i in range(len(mgr.retrieved_memories)):
                        if not mgr.with_skills_mask[i]:
                            mgr.retrieved_memories[i] = {'task_skills': [], 'step_skills': [], 'query_text': query_texts[i] if i < len(query_texts) else ''}
            elif mode == 'task_step' and hasattr(mgr.retrieval_memory, 'retrieve_step_skills_batch'):
                # task_skills unchanged within episode: reuse from reset; only retrieve step_skills by current step content vs cached embeddings
                _rr = getattr(mgr, '_reranker', None)
                _req_k = _rr.pool_size if _rr is not None else top_k_step
                step_res = mgr.retrieval_memory.retrieve_step_skills_batch(query_texts, top_k=_req_k)
                step_res = apply_step_threshold(mgr, step_res)
                prev = mgr.retrieved_memories if mgr.retrieved_memories is not None and len(mgr.retrieved_memories) == len(mgr.tasks) else None
                mgr.retrieved_memories = [
                    {
                        'task_skills': prev[i]['task_skills'] if prev else [],
                        'step_skills': step_res[i]['step_skills'],
                        'query_text': step_res[i].get('query_text', query_texts[i]),
                    }
                    for i in range(len(mgr.tasks))
                ]
                if _rr is not None:
                    for i, mem in enumerate(mgr.retrieved_memories):
                        sel, meta = _rr.rerank(mem.get('step_skills', []) or [], top_k_step, pool='step')
                        mem['step_skills'] = sel
                        if meta is not None:
                            mgr._rr_pending[('step', i)] = meta
                # group_ab only: in per_skill mode with_skills_mask means "episode had >= 1
                # injected skill so far" (metrics / reflection), and must not gate step
                # retrieval -- otherwise episodes whose task-skill coins all came up tails
                # (or with no task candidates) never see a step skill.
                if getattr(mgr, '_psi', None) is None and getattr(mgr, 'with_skills_mask', None) is not None:
                    for i in range(len(mgr.retrieved_memories)):
                        if not mgr.with_skills_mask[i]:
                            mgr.retrieved_memories[i] = {'task_skills': [], 'step_skills': [], 'query_text': query_texts[i] if i < len(query_texts) else ''}
            else:
                mgr.retrieved_memories = [{'task_skills': [], 'step_skills': [], 'query_text': ''} for _ in mgr.tasks]
    if query_texts is None and text_obs and mgr.tasks:
        query_texts = [f"{mgr.tasks[i]}\n\nCurrent observation: {text_obs[i]}" for i in range(len(text_obs))]

    if getattr(mgr, '_psi', None) is not None and mgr.config.env.get('use_skills_only_memory', False):
        # `dones` belongs to the action just taken: retrievals in this call are
        # for the NEXT turn, so an episode finishing now must stop recording first.
        mgr._psi.mark_done(dones)
        mgr._ps_turn = getattr(mgr, '_ps_turn', 0) + 1
        if not getattr(mgr, 'force_no_skills', False) and mgr.retrieved_memories is not None:
            for i in range(len(mgr.retrieved_memories)):
                if mgr._psi.is_done(i):
                    mgr._rr_pending.pop(('step', i), None)
                    continue
                mem = mgr.retrieved_memories[i]
                _m = mgr._rr_pending.pop(('step', i), None)
                if _m is not None:
                    mgr._psi.note_rerank(i, 'step', mgr._ps_turn, _m)
                mem['step_skills'] = mgr._psi.filter_pool(i, mem.get('step_skills', []) or [], 'step', mgr._ps_turn)
                try:
                    mgr._psi.note_block_chars(i, len(mgr.retrieval_memory.format_for_prompt(mem)))
                except Exception:
                    pass
            if not getattr(mgr, 'val_rollout_always_skills', False) and not getattr(mgr, 'force_no_skills', False):
                mgr.with_skills_mask = np.asarray(mgr._psi.any_injected_mask(), dtype=bool)

    return query_texts


def apply_step_threshold(mgr, step_res):
    """v5: client-side similarity floor for the step pool (management.similarity_threshold_step).
    The service keeps returning its top-k; candidates below the floor are dropped and
    NOT topped up, so a turn may get fewer than top_k_step step skills."""
    try:
        mgr = (mgr.config.env.get('skills_only_memory') or {}).get('management') or {}
        thr = mgr.get('similarity_threshold_step', None)
    except Exception:
        thr = None
    if thr is None:
        return step_res
    thr = float(thr)
    out = []
    for r in step_res:
        sk = [x for x in (r.get('step_skills') or []) if x.get('similarity') is None or float(x['similarity']) >= thr]
        out.append({**r, 'step_skills': sk})
    return out

