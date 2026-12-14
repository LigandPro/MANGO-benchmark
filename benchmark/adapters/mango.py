"""MANGO v1.0.0 provides training, regularization and experience replay."""

import yaml

from benchmark.results import PRIORS


def configure(settings, prior, directory, weights, seed):
    assets = PRIORS[prior]
    checkpoint = str(weights / assets["checkpoint"])
    config = dict(
        settings,
        seed=seed,
        model={"prior_ckpt": checkpoint, "agent_ckpt": checkpoint},
        tokenizer={"tokenizer_path": str(weights / assets["tokenizer"])},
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
