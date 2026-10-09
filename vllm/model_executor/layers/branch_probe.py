"""Frozen setting-A classifier on the final hidden state used for next logits."""

import torch


class BranchProbe:
    def __init__(self, path, device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("group") != "A":
            raise ValueError("Online branch probe currently supports ABCD setting A only")
        transform, head = checkpoint["transform"], checkpoint["head"]
        mean = transform["mean"].float()
        components = transform["components"].float()
        scale = transform["scale"].float()
        # Fold PCA, feature scaling and the linear classifier into one vector.
        weight = components @ (head["weight"].float() / scale)
        bias = head["bias"].float() - mean @ weight
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError("Nonfinite branch probe parameters")
        self.weight, self.bias = weight.to(device), bias.to(device)

    def __call__(self, hidden):
        hidden = hidden.float()
        if hidden.shape[-1] != self.weight.numel():
            raise ValueError("Branch probe hidden dimension does not match model")
        normalized = hidden / hidden.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        return normalized @ self.weight + self.bias


def score_branch_probe(hidden, metadata, cache, logprobs=None):
    groups = metadata.seq_groups or []
    paths = {
        g.sampling_params.tree_search_params.branch_probe_path
        for g in groups
        if g.sampling_params.tree_search_params is not None
        and g.sampling_params.tree_search_params.resolved_branch_trigger_mode() in {"probe", "probe_entropy"}
    }
    if not paths:
        return None
    # The existing tree engine maps one sampled row per group. Fail explicitly
    # on batches that violate that mapping rather than silently score a wrong row.
    if any(g.sampling_params.prompt_logprobs is not None or
           len(g.sample_indices) > 1 for g in groups):
        raise ValueError("Probe tree decoding requires n=1 and no prompt_logprobs")
    if len(paths) != 1:
        raise ValueError("Use one branch probe checkpoint per batch")
    path = next(iter(paths))
    if path not in cache:
        cache[path] = BranchProbe(path, hidden.device)
    selected = hidden.index_select(0, metadata.selected_token_indices)
    # Preserve the existing probe-only batch behavior. Combined gating invokes
    # the classifier only for high-entropy sampled rows, using the exact
    # distribution consumed by the engine's branch gate.
    combined = any(g.sampling_params.tree_search_params is not None and
                   g.sampling_params.tree_search_params.resolved_branch_trigger_mode()
                   == "probe_entropy" for g in groups)
    if not combined:
        return cache[path](selected).tolist()
    if logprobs is None or len(logprobs) != len(selected):
        raise ValueError("Combined probe gate requires aligned sampler logprobs")
    eligible = []
    for g in groups:
        params = g.sampling_params.tree_search_params
        if params is None:
            continue
        mode = params.resolved_branch_trigger_mode()
        for row in g.sample_indices:
            if mode == "probe":
                eligible.append(row)
            elif mode == "probe_entropy":
                lp = logprobs[row].float()
                lp = lp[torch.isfinite(lp)]
                entropy = -(lp.exp() * lp).sum()
                if torch.isfinite(entropy) and entropy >= params.entropy_threshold:
                    eligible.append(row)
    scores = [None] * len(selected)
    if eligible:
        index = torch.tensor(eligible, device=selected.device, dtype=torch.long)
        for row, value in zip(eligible, cache[path](selected.index_select(0, index)).tolist()):
            scores[row] = value
    return scores
