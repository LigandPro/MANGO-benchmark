"""MANGO v1.0.0 provides training, regularization and experience replay."""

from pathlib import Path

import yaml

from benchmark.results import PRIORS


def resolve_assets(prior, weights):
    """Resolve either the original full checkpoint layout or the public Zenodo layout."""
    weights = Path(weights)
    assets = PRIORS[prior]
    full_ckpt = weights / assets["checkpoint"]
    pub_ckpt = weights / assets["public_checkpoint"] if "public_checkpoint" in assets else None
    if full_ckpt.exists():
        checkpoint = full_ckpt
    elif pub_ckpt is not None and pub_ckpt.exists():
        checkpoint = pub_ckpt
    else:
        checkpoint = full_ckpt

    checkpoint_hashes = [assets["checkpoint_sha256"]]
    if "public_checkpoint_sha256" in assets:
        checkpoint_hashes.append(assets["public_checkpoint_sha256"])

    full_tok = weights / assets["tokenizer"]
    pub_tok = weights / assets["public_tokenizer"] if "public_tokenizer" in assets else None
    if full_tok.exists():
        tokenizer = full_tok
    elif pub_tok is not None and pub_tok.exists():
        tokenizer = pub_tok
    else:
        tokenizer = full_tok

    return checkpoint, tuple(checkpoint_hashes), tokenizer, assets["tokenizer_sha256"]


def configure(settings, prior, directory, weights, seed):
    checkpoint, _, tokenizer, _ = resolve_assets(prior, weights)
    config = dict(
        settings,
        seed=seed,
        model={"prior_ckpt": str(checkpoint), "agent_ckpt": str(checkpoint)},
        tokenizer={"tokenizer_path": str(tokenizer)},
        training=dict(
            settings["training"],
            output_dir=str(directory),
            log_dir=str(directory / "logs"),
            experiment_name=prior,
        ),
    )
    path = directory / "mango.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def run(oracle, settings, directory, weights, seed, prior):
    from mango.mol_tokenizers.factory import TokenizerFactory
    from mango.RL.config import load_config
    from mango.RL.reinvent_rl_train import train

    def reward(smiles, return_detailed=False):
        values = oracle(smiles)
        return (values, {}) if return_detailed else values

    config = load_config(str(configure(settings, prior, directory, weights, seed)))
    tokenizer = TokenizerFactory.from_pretrained(
        path=config.tokenizer.tokenizer_path, modifiers_config=None
    )
    train(config, tokenizer, reward)
