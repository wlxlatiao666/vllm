# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only tests for tree trigger and candidate-budget helpers."""

from types import SimpleNamespace

import pytest

from vllm.engine.llm_engine import LLMEngine
from vllm.sampling_params import TreeSearchParams


class FakeSequence:
    def __init__(self, token_ids, *, output_len=4, tree_depth=0):
        self._token_ids = list(token_ids)
        self._output_len = output_len
        self.tree_depth = tree_depth

    def get_token_ids(self):
        return self._token_ids

    def get_output_len(self):
        return self._output_len


def test_random_trigger_probability_boundaries_skip_entropy():
    engine = object.__new__(LLMEngine)

    def fail_if_entropy_is_computed(_):
        raise AssertionError("random trigger must not calculate entropy")

    engine._calculate_entropy = fail_if_entropy_is_computed
    sequence = FakeSequence([1, 2, 3, 4])

    for probability, expected in ((0.0, False), (1.0, True)):
        params = SimpleNamespace(
            seed=7,
            tree_search_params=TreeSearchParams(
                branch_trigger_mode="random",
                random_branch_probability=probability,
                min_seg_length=0,
            ),
        )
        assert engine._should_create_branches(
            sequence, logprobs=None, sampling_params=params) is expected


def test_random_trigger_hashes_full_branch_path():
    params = SimpleNamespace(seed=11)
    # Same length/depth and same last four tokens, but a different earlier path.
    first = FakeSequence([100, 2, 3, 4, 5])
    second = FakeSequence([200, 2, 3, 4, 5])
    first_value = LLMEngine._tree_random_branch_value(first, params)
    second_value = LLMEngine._tree_random_branch_value(second, params)
    assert first_value != second_value
    # The rolling cache must not change the deterministic value on a repeat.
    assert LLMEngine._tree_random_branch_value(first, params) == first_value


def test_leaf_budget_caps_each_split():
    token_ids = [10, 11, 12, 13]
    tree_params = TreeSearchParams(max_num_leaves=3)

    def group_with_leaf_count(count):
        return SimpleNamespace(assembled_seq_group=SimpleNamespace(
            seqs=[SimpleNamespace(is_leaf=True) for _ in range(count)]))

    assert LLMEngine._cap_tree_branch_token_ids(
        group_with_leaf_count(1), token_ids, tree_params) == token_ids[:3]
    assert LLMEngine._cap_tree_branch_token_ids(
        group_with_leaf_count(2), token_ids, tree_params) == token_ids[:2]
    assert LLMEngine._cap_tree_branch_token_ids(
        group_with_leaf_count(3), token_ids, tree_params) == []

    legacy_params = TreeSearchParams(max_num_leaves=None)
    assert LLMEngine._cap_tree_branch_token_ids(
        group_with_leaf_count(99), token_ids, legacy_params) == token_ids


def test_iid_branch_sampling_preserves_duplicates_and_masks_invalid():
    import torch
    params = TreeSearchParams(branch_sampling='sample_with_replacement')
    # A one-token distribution must still produce k children, not one unique child.
    lp = torch.tensor([-float('inf'), 0., float('nan')])
    assert LLMEngine._select_tree_branch_token_ids(lp, 4, params) == [1, 1, 1, 1]
    engine = object.__new__(LLMEngine)
    engine._get_tree_decoding_max_token_id = lambda _: 2
    assert engine._sanitize_tree_branch_token_ids([1, 1, 1, 1]) == [1, 1, 1, 1]


def test_iid_branch_sampling_matches_categorical_probabilities():
    import torch
    torch.manual_seed(123)
    params = TreeSearchParams(branch_sampling='sample_with_replacement')
    draws = LLMEngine._select_tree_branch_token_ids(torch.tensor([.8, .2]).log(), 20000, params)
    assert abs(draws.count(0) / len(draws) - .8) < .015


def test_iid_child_streams_are_distinct():
    import ast
    import hashlib
    from pathlib import Path
    import vllm.sequence
    source = ast.parse(Path(vllm.sequence.__file__).read_text())
    gate = next(n for n in ast.walk(source) if isinstance(n, ast.If)
                and 'sample_with_replacement' in ast.unparse(n.test))
    seeds=[]
    for i in range(4):
        params=SimpleNamespace(tree_search_params=TreeSearchParams(branch_sampling='sample_with_replacement'))
        namespace=dict(params=params,parent_seq_group=SimpleNamespace(sampling_params=SimpleNamespace(seed=42)),i=i,hashlib=hashlib)
        exec(compile(ast.Module(body=[gate],type_ignores=[]),'actual-child-seed','exec'),namespace)
        seeds.append(params.seed)
    assert len(set(seeds))==4


@pytest.mark.parametrize('legacy_temperature', [None, 0.7, 1.0, 2.0])
def test_branch_credit_reuses_rollout_distribution(legacy_temperature):
    import math
    import torch
    params = TreeSearchParams(branch_temperature=legacy_temperature)
    values = LLMEngine._tree_selected_branch_logprobs(
        torch.tensor([.64, .16, .20, 0.]).log(), [0, 1, 0], params)
    assert math.isclose(math.exp(values[0]), .64, rel_tol=1e-6)
    assert math.isclose(math.exp(values[1]), .16, rel_tol=1e-6)
    assert sum(map(math.exp, values.values())) < 1.0


def test_branch_credit_rejects_zero_probability_token():
    import pytest
    import torch
    with pytest.raises(ValueError, match="finite"):
        LLMEngine._tree_selected_branch_logprobs(
            torch.tensor([0., -float('inf')]), [1], TreeSearchParams())


def test_branch_children_inherit_path_probability():
    import math
    from vllm.sequence import ParallelSampleSequenceGroup
    # Exercise actual branch construction without allocating model/KV state.
    for deferred in (False, True):
        params = SimpleNamespace(
            tree_search_params=SimpleNamespace(branch_sampling='sample', enable_tree_search=True),
            seed=None, max_tokens=20)
        import copy
        params.clone = lambda: copy.deepcopy(params)
        parent = SimpleNamespace(
            seq_id=1, branch_path_logprob=math.log(.6),
            get_token_ids=lambda: [10, 11, 12, 13], get_output_len=lambda: 2,
            tree_depth=1, pending_branch_token_ids=[20, 21],
            pending_branch_logprobs={20: math.log(.5), 21: math.log(.2)})
        parent_group = SimpleNamespace(seqs=[parent], sampling_params=params)
        assembled = SimpleNamespace(
            seqs=[parent], sampling_params=params, arrival_time=0,
            lora_request=None, prompt_adapter_request=None,
            trace_headers=None, priority=0)
        group = SimpleNamespace(assembled_seq_group=assembled,
                                to_be_finished={'parent': parent_group},
                                seq_id_to_index={}, finish_seq=lambda _: None)
        engine = SimpleNamespace(
            _sanitize_tree_branch_token_ids=lambda ids, _: ids,
            _add_processed_request=lambda *args, **kwargs: SimpleNamespace(seqs=[SimpleNamespace()]),
            seq_id_to_seq_group={})
        ParallelSampleSequenceGroup.add_tree_branches(
            group, 'parent', [20, 21], engine, deferred=deferred,
            branch_logprobs=parent.pending_branch_logprobs)
        assert math.isclose(math.exp(assembled.seqs[1].branch_path_logprob), .3)
        assert math.isclose(math.exp(assembled.seqs[2].branch_path_logprob), .12)
        assert parent.pending_branch_logprobs is None


def test_deferred_branch_credit_uses_saved_step_distribution():
    import torch
    engine = object.__new__(LLMEngine)
    params = SimpleNamespace(tree_search_params=TreeSearchParams(
        enable_tree_search=True, branch_trigger_mode='entropy_waad',
        tau_importance=.1, entropy_threshold=0., min_seg_length=0,
        branching_factor=2, max_tree_depth=3))
    seq = SimpleNamespace(pending_branch_token_ids=None, tree_depth=0,
                          get_output_len=lambda: 3, is_finished=lambda: False)
    captured = []
    group = SimpleNamespace(
        assembled_seq_group=SimpleNamespace(sampling_params=params, seqs=[seq], lora_request=None),
        to_be_finished={'request': SimpleNamespace(sampling_params=params)},
        seq_id_to_index={'request': 0},
        add_tree_branches=lambda *args, **kwargs: captured.append(kwargs))
    engine.seq_id_to_seq_group = {'request': group}
    engine._get_tree_decoding_max_token_id = lambda _: 1
    engine._select_tree_branch_token_ids = lambda *_: [0, 1]
    metadata = [SimpleNamespace(do_sample=True, is_prompt=False, request_id='request')]
    first = torch.tensor([[.8, .2]]).log()
    engine._process_tree_decoding([SimpleNamespace(logprobs=first)], metadata)
    assert seq.pending_branch_token_ids == [0, 1]
    engine._process_tree_decoding(
        [SimpleNamespace(logprobs=torch.tensor([[.1, .9]]).log(), importance_scores=[1.])],
        metadata)
    assert captured[0]['deferred'] is True
    torch.testing.assert_close(torch.tensor(list(captured[0]['branch_logprobs'].values())), first[0])


@pytest.mark.parametrize('temperature,top_p,top_k', [
    (0.7, 1.0, 20), (0.7, 0.8, 20), (1.2, 0.9, 8),
])
@pytest.mark.parametrize('legacy_temperature', [None, 0.7, 2.0])
def test_branches_use_regular_sampler_probabilities(
        monkeypatch, temperature, top_p, top_k, legacy_temperature):
    import torch
    from vllm.model_executor.layers.sampler import _apply_top_k_top_p

    # Exercise the actual regular sampler's temperature + top-k/top-p path.
    logits = torch.linspace(-2., 2., 40).unsqueeze(0) / temperature
    filtered = _apply_top_k_top_p(
        logits, torch.tensor([top_p]), torch.tensor([top_k]))
    probabilities = filtered.softmax(-1)[0]
    logprobs = filtered.log_softmax(-1)[0]
    kept = torch.isfinite(logprobs).nonzero().flatten()
    assert len(kept) <= top_k
    if top_p == 1.0:
        assert len(kept) == top_k
    sampled = [int(kept[-1]), int(kept[-2])]
    calls = []

    def capture_multinomial(probs, count, replacement):
        calls.append(count)
        assert count == 2 and replacement
        torch.testing.assert_close(probs, probabilities)
        assert torch.count_nonzero(probs[~torch.isfinite(logprobs)]) == 0
        return torch.tensor(sampled)

    monkeypatch.setattr(torch, 'multinomial', capture_multinomial)
    params = TreeSearchParams(branch_sampling='sample_with_replacement',
                              branch_temperature=legacy_temperature)
    assert LLMEngine._select_tree_branch_token_ids(logprobs, 2, params) == sampled
    assert calls == [2]
    credit = LLMEngine._tree_selected_branch_logprobs(logprobs, sampled, params)
    torch.testing.assert_close(torch.tensor([credit[i] for i in sampled]),
                               logprobs[sampled])


def test_legacy_branch_temperature_warns(monkeypatch):
    import vllm.sampling_params as sampling_params
    messages = []
    monkeypatch.setattr(sampling_params.logger, 'warning', messages.append)
    TreeSearchParams(branch_temperature=0.7)
    assert len(messages) == 1
    assert 'branch_temperature is deprecated and ignored' in messages[0]
