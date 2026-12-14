"""ACEGEN GRU with augmented likelihood and prioritized replay."""

import random
from copy import deepcopy

import numpy as np


def log_prob(model, batch):
    inputs = batch.select(*model.in_keys, strict=False)
    return model.get_dist(inputs).log_prob(batch.get("action"))


def loss(batch, actor, prior, sigma):
    import torch

    mask = batch.get("mask").squeeze(-1)
    keys = batch.keys()  # TensorDict membership is defined on the keys view.
    if "prior_log_prob" not in keys:
        with torch.no_grad():
            batch.set("prior_log_prob", log_prob(prior, batch))
    agent_ll = (log_prob(actor, batch) * mask).sum(-1)
    prior_ll = (batch.get("prior_log_prob") * mask).sum(-1)
    reward = batch.get(("next", "reward")).squeeze(-1).sum(-1)
    return (prior_ll + sigma * reward - agent_ll).square(), agent_ll


def run(oracle, settings, directory, weights, seed, prior):
    import torch
    from acegen._compat import isin, remove_duplicates
    from acegen.models import adapt_state_dict, models
    from acegen.rl_env import TokenEnv, generate_complete_smiles
    from acegen.vocabulary import Vocabulary
    from torchrl.data import (
        LazyTensorStorage,
        PrioritizedSampler,
        TensorDictMaxValueWriter,
        TensorDictReplayBuffer,
    )
    from torchrl.envs import InitTracker, TransformedEnv
    from torchrl.modules.utils import get_primers_from_module

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    create, _, _, vocab_path, checkpoint, tokenizer = models[settings["prior"]]
    vocab = Vocabulary.load(vocab_path, tokenizer=tokenizer)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    actor, sampler = create(vocabulary_size=len(vocab))
    actor.to(device)
    sampler.to(device)
    sampler.load_state_dict(adapt_state_dict(deepcopy(state), sampler.state_dict()))
    reference, _ = create(vocabulary_size=len(vocab))
    reference.load_state_dict(adapt_state_dict(deepcopy(state), reference.state_dict()))
    reference.to(device)
    optimizer = torch.optim.Adam(
        actor.parameters(),
        lr=settings["lr"],
        eps=settings["eps"],
        weight_decay=settings["weight_decay"],
    )
    env = TransformedEnv(
        TokenEnv(
            start_token=vocab.start_token_index,
            end_token=vocab.end_token_index,
            length_vocabulary=len(vocab),
            batch_size=settings["batch_size"],
            max_length=settings["max_length"],
            device=device,
        )
    )
    env.append_transform(InitTracker())
    primers = get_primers_from_module(sampler)
    if primers:
        env.append_transform(primers)
    storage = LazyTensorStorage(settings["replay_capacity"], device=device)
    replay = TensorDictReplayBuffer(
        storage=storage,
        sampler=PrioritizedSampler(storage.max_size, alpha=1.0, beta=1.0),
        batch_size=settings["replay_batch_size"],
        writer=TensorDictMaxValueWriter(rank_key="priority"),
        priority_key="priority",
    )
    for _ in range(settings["steps"]):
        # Score in emission order, then deduplicate sequences for the update.
        batch = generate_complete_smiles(
            policy_sample=sampler,
            policy_evaluate=actor,
            vocabulary=vocab,
            scoring_function=oracle,
            environment=env,
            remove_duplicates=False,
        )
        batch = remove_duplicates(batch, key="action")
        error, ll = loss(batch, actor, reference, settings["sigma"])
        if len(replay) > settings["replay_batch_size"]:
            replay_error, replay_ll = loss(replay.sample(), actor, reference, settings["sigma"])
            error = torch.cat((error, replay_error))
            ll = torch.cat((ll, replay_ll))
        objective = error.mean() - 5000 * (1 / ll).mean()
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        entries = batch.clone()
        entries.batch_size = [entries.batch_size[0]]
        if len(replay):
            entries = entries[~isin(input=entries, key="action", reference=replay[:])]
        if len(entries):
            reward = entries.get(("next", "reward"))
            entries.set("priority", reward.reshape(len(entries), -1).max(dim=-1).values)
            replay.extend(entries)
