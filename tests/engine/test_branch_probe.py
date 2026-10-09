from types import SimpleNamespace

import pytest
import torch

from vllm.engine.llm_engine import LLMEngine
from vllm.model_executor.layers.branch_probe import BranchProbe, score_branch_probe
from vllm.sampling_params import TreeSearchParams


def test_folded_probe_and_selected_rows(tmp_path):
    torch.manual_seed(9)
    mean, components, scale = torch.randn(8), torch.randn(8, 3), torch.rand(3) + .1
    weight, bias = torch.randn(3), torch.tensor(.3)
    path = str(tmp_path / 'A.pt')
    torch.save(dict(group='A', transform=dict(mean=mean, components=components, scale=scale),
                    head=dict(weight=weight, bias=bias)), path)
    h = torch.randn(6, 8)
    normalized = h / h.square().mean(-1, keepdim=True).sqrt()
    reference = ((normalized - mean) @ components / scale) @ weight + bias
    torch.testing.assert_close(BranchProbe(path, 'cpu')(h), reference)
    params = TreeSearchParams(branch_trigger_mode='probe', branch_probe_path=path,
                              branch_probe_threshold=0.)
    metadata = SimpleNamespace(selected_token_indices=torch.tensor([4, 1]), seq_groups=[
        SimpleNamespace(sampling_params=SimpleNamespace(tree_search_params=params,
                        prompt_logprobs=None), sample_indices=[0]),
        SimpleNamespace(sampling_params=SimpleNamespace(tree_search_params=None,
                        prompt_logprobs=None), sample_indices=[1])])
    scores = score_branch_probe(h, metadata, {})
    torch.testing.assert_close(torch.tensor(scores), reference[[4, 1]])


def test_probe_trigger_is_independent_of_entropy():
    engine = object.__new__(LLMEngine)
    engine._calculate_entropy = lambda _: pytest.fail('must not calculate entropy')
    seq = SimpleNamespace(tree_depth=0, get_output_len=lambda: 12)
    params = SimpleNamespace(tree_search_params=TreeSearchParams(
        branch_trigger_mode='probe', branch_probe_path='A.pt', branch_probe_threshold=.5))
    assert engine._should_create_branches(seq, None, params, probe_score=.5)
    assert not engine._should_create_branches(seq, None, params, probe_score=.49)
    with pytest.raises(RuntimeError):
        engine._should_create_branches(seq, None, params)
    seq.tree_depth = 3
    assert not engine._should_create_branches(seq, None, params, probe_score=10.)


def test_probe_requires_explicit_threshold():
    with pytest.raises(ValueError):
        TreeSearchParams(branch_trigger_mode='probe', branch_probe_path='A.pt')


def test_combined_trigger_requires_both_thresholds():
    engine = object.__new__(LLMEngine)
    engine._calculate_entropy = lambda value: value
    seq = SimpleNamespace(tree_depth=0, get_output_len=lambda: 12)
    params = SimpleNamespace(tree_search_params=TreeSearchParams(
        branch_trigger_mode='probe_entropy', branch_probe_path='A.pt',
        branch_probe_threshold=.5, entropy_threshold=1.))
    assert not engine._should_create_branches(seq, .9, params)
    assert not engine._should_create_branches(seq, 1., params, probe_score=.49)
    assert engine._should_create_branches(seq, 1., params, probe_score=.5)
    with pytest.raises(RuntimeError):
        engine._should_create_branches(seq, 1., params)


def test_combined_only_scores_high_entropy_rows():
    class RecordingProbe:
        def __call__(self, h):
            assert h.shape == (1, 8)
            return torch.tensor([.75])
    params = TreeSearchParams(branch_trigger_mode='probe_entropy',
        branch_probe_path='conditional.pt', branch_probe_threshold=.5, entropy_threshold=.5)
    metadata = SimpleNamespace(selected_token_indices=torch.tensor([2, 0]), seq_groups=[
        SimpleNamespace(sampling_params=SimpleNamespace(tree_search_params=params,
                        prompt_logprobs=None), sample_indices=[i]) for i in range(2)])
    lp = torch.tensor([[0., -float('inf')], [-.69314718, -.69314718]])
    scores = score_branch_probe(torch.randn(3, 8), metadata,
                               {'conditional.pt': RecordingProbe()}, logprobs=lp)
    assert scores == [None, .75]
