from types import SimpleNamespace

import pytest

from vllm.engine.output_processor.stop_checker import StopChecker
from vllm.inputs import token_inputs
from vllm.sampling_params import SamplingParams
from vllm.sequence import (Logprob, ParallelSampleSequenceGroup, Sequence,
                           SequenceStatus)


@pytest.mark.parametrize('budget', [1, 2, 64])
@pytest.mark.parametrize('branch_token', [None, 42])
def test_local_generation_budget(budget, branch_token):
    sequence = Sequence(1, token_inputs(prompt_token_ids=[10, 42]), 16,
                        eos_token_id=2)
    sequence.new_branch_token_id = branch_token
    params = SamplingParams(max_tokens=budget, detokenize=False)
    checker = StopChecker(4096, lambda _: None)
    assert sequence.get_output_len() == 0
    for count in range(1, budget + 1):
        sequence.append_token_id(42, {42: Logprob(-1.0)})
        checker.maybe_stop_sequence(sequence, 0, params)
        assert sequence.get_output_len() == count
        assert sequence.is_finished() == (count == budget)
    assert sequence.status == SequenceStatus.FINISHED_LENGTH_CAPPED


def test_stop_after_budget_overshoot():
    sequence = Sequence(1, token_inputs(prompt_token_ids=[10]), 16)
    for _ in range(2):
        sequence.append_token_id(42, {42: Logprob(-1.0)})
    StopChecker(4096, lambda _: None).maybe_stop_sequence(
        sequence, 0, SamplingParams(max_tokens=1))
    assert sequence.status == SequenceStatus.FINISHED_LENGTH_CAPPED


@pytest.mark.parametrize('deferred', [False, True])
@pytest.mark.parametrize('remaining', [-63, 0, 1, 5])
def test_branch_budget_before_parent_mutation(deferred, remaining):
    params = SamplingParams(max_tokens=70, temperature=0.7, top_p=1.0, top_k=20)
    from vllm.sampling_params import TreeSearchParams
    params.tree_search_params = TreeSearchParams()
    parent = SimpleNamespace(
        get_output_len=lambda: 70 + int(deferred) - remaining,
        get_token_ids=lambda: [10, 11, 12, 13],
        is_leaf=True, status=SequenceStatus.RUNNING,
        pending_branch_token_ids=[42], pending_branch_logprobs={42: -1.0},
        tree_depth=1, seq_id=1, branch_path_logprob=0.0)
    parent_group = SimpleNamespace(seqs=[parent], sampling_params=params)
    assembled = SimpleNamespace(
        seqs=[parent], sampling_params=params, lora_request=None,
        arrival_time=0, prompt_adapter_request=None, trace_headers=None,
        priority=0)
    finished = []
    requests = []
    group = SimpleNamespace(
        assembled_seq_group=assembled, to_be_finished={'parent': parent_group},
        seq_id_to_index={}, finish_seq=finished.append)

    def create_request(*args, **kwargs):
        requests.append(kwargs['params'].clone())
        return SimpleNamespace(seqs=[SimpleNamespace()])

    engine = SimpleNamespace(
        _sanitize_tree_branch_token_ids=lambda ids, _: ids,
        _add_processed_request=create_request, seq_id_to_seq_group={})
    ParallelSampleSequenceGroup.add_tree_branches(
        group, 'parent', [42], engine, deferred=deferred,
        branch_logprobs={42: -1.0})
    if remaining <= 0:
        assert not requests and not finished
        assert parent.is_leaf and parent.status == SequenceStatus.RUNNING
        assert parent.pending_branch_token_ids is None
        assert parent.pending_branch_logprobs is None
    else:
        assert requests[0].max_tokens == remaining
        assert requests[0].temperature == 0.7
        assert requests[0].top_p == 1.0
        assert requests[0].top_k == 20
        assert finished == [parent_group]
        assert not parent.is_leaf
