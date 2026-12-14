"""DrugEx SequenceExplorer scores both policy and best-state samples."""

import random

import numpy as np
from rdkit import Chem


def run(oracle, settings, directory, weights, seed, prior):
    import torch
    from drugex.data.corpus.vocabulary import VocSmiles
    from drugex.training.environment import DrugExEnvironment
    from drugex.training.explorers.sequence_explorer import SequenceExplorer
    from drugex.training.generators.sequence_rnn import SequenceRNN
    from drugex.training.monitors import NullMonitor
    from drugex.training.rewards import WeightedSum
    from drugex.training.scorers.interfaces import Scorer

    class TaskScore(Scorer):
        def getKey(self):
            return "OracleScore"

        def getScores(self, mols, frags=None):
            smiles = [Chem.MolToSmiles(m) if m is not None else "" for m in mols]
            return np.asarray(oracle(smiles), dtype=np.float32)

    class Explorer(SequenceExplorer):
        def getNovelMoleculeMetrics(self, scores):
            # The native mean is undefined for an entirely invalid validation draw.
            values = super().getNovelMoleculeMetrics(scores)
            if not scores.Valid.any():
                values.update(avg_amean=0.0, avg_gmean=0.0)
            return values

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    vocab = VocSmiles.fromFile(
        str(weights / "chembl_31_smiles_rnn_PT.vocab"), False, max_len=settings["max_length"]
    )

    def network():
        return SequenceRNN(
            vocab,
            embed_size=settings["embedding"],
            hidden_size=settings["hidden"],
            is_lstm=True,
            lr=settings["lr"],
            device=device,
            use_gpus=(0,),
        )

    agent = network()
    agent.loadStatesFromFile(str(weights / "chembl_31_smiles_rnn_PT.pkg"))
    mutate = network()
    mutate.loadStates(agent.getModel())
    env = DrugExEnvironment(scorers=[TaskScore()], thresholds=[0.0], reward_scheme=WeightedSum())
    explorer = Explorer(
        agent,
        env=env,
        optim=torch.optim.Adam(agent.parameters(), lr=settings["lr"]),
        mutate=mutate,
        crover=agent,
        batch_size=settings["batch_size"],
        epsilon=settings["epsilon"],
        beta=settings["beta"],
        n_samples=settings["samples"],
        device=device,
        use_gpus=(0,),
    )
    epochs = settings["epochs"]
    # DrugEx reads the monitor argument directly after its first validation batch.
    explorer.fit(
        monitor=NullMonitor(),
        epochs=epochs,
        patience=epochs,
        min_epochs=1,
        criteria="avg_amean",
        reload_interval=epochs,
    )
    if explorer.bestState is not None:
        agent.load_state_dict(explorer.bestState)
    agent.generate(
        num_samples=settings["final_pool"],
        batch_size=settings["batch_size"],
        evaluator=env,
        drop_invalid=False,
        drop_duplicates=False,
        raw_scores=True,
        progress=False,
    )
