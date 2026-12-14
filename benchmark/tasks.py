"""Scorers for the 25 archived tasks. Only the QSAR tasks require PyTDC."""

import math
import re
from collections import Counter
from functools import lru_cache

from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D

from .results import TASKS

DESCRIPTORS = {
    "qed": QED.qed,
    "logp": Crippen.MolLogP,
    "tpsa": rdMolDescriptors.CalcTPSA,
    "bertz": Descriptors.BertzCT,
    "num_rings": rdMolDescriptors.CalcNumRings,
    "num_aromatic_rings": rdMolDescriptors.CalcNumAromaticRings,
}


def geometric(values):
    if min(values) <= 0:
        return 0.0
    return math.exp(sum(map(math.log, values)) / len(values))


def isomer(mol, formula):
    counts = Counter(atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms())
    targets = {e: int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)}
    terms = [math.exp(-0.5 * (counts[e] - n) ** 2) for e, n in targets.items()]
    # The total atom count uses twice the elemental standard deviation.
    terms.append(math.exp(-0.5 * ((sum(counts.values()) - sum(targets.values())) / 2) ** 2))
    return geometric(terms)


@lru_cache
def generator(kind):
    if kind == "ap":
        return rdFingerprintGenerator.GetAtomPairGenerator(maxDistance=10)
    radius = {"ecfp4": 2, "fcfp4": 2, "ecfp6": 3}[kind]
    features = rdFingerprintGenerator.GetMorganFeatureAtomInvGen() if kind == "fcfp4" else None
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, atomInvariantsGenerator=features
    )


def fingerprint(mol, kind):
    if kind == "phco":
        return Generate.Gen2DFingerprint(mol, Gobbi_Pharm2D.factory)
    return generator(kind).GetSparseCountFingerprint(mol)


@lru_cache
def reference(target, kind):
    return fingerprint(Chem.MolFromSmiles(target), kind)


@lru_cache
def pattern(smarts):
    return Chem.MolFromSmarts(smarts)


def component(mol, spec):
    name = spec["metric"]
    if name == "fingerprint_similarity":
        kind = spec["fingerprint"]
        return DataStructs.TanimotoSimilarity(
            fingerprint(mol, kind), reference(spec["target"], kind)
        )
    if name == "isomer_score":
        return isomer(mol, spec["formula"])
    if name == "atom_count":
        return sum(atom.GetSymbol() == spec["element"] for atom in mol.GetAtoms())
    if name == "substructure_match":
        return float(mol.HasSubstructMatch(pattern(spec["smarts"])) != spec["inverse"])
    return DESCRIPTORS[name](mol)


def transform(x, spec):
    if not math.isfinite(x):
        raise ValueError(f"Non-finite value for {spec['metric']}: {x}")
    kind = spec.get("transform", "identity")
    if kind == "identity":
        return max(0.0, min(1.0, x))
    if kind == "linear_threshold":
        return min(1.0, x / spec["high"])
    delta = x - spec["mu"]
    if kind == "min_gaussian":
        delta = max(delta, 0)
    elif kind == "max_gaussian":
        delta = min(delta, 0)
    elif kind != "gaussian":
        raise ValueError(kind)
    return math.exp(-(delta**2) / (2 * spec["sigma"] ** 2))


def score(task, mol):
    spec = TASKS[task]
    values = [transform(component(mol, c), c) for c in spec["components"]]
    if spec["aggregation"] == "geometric_mean":
        return geometric(values)
    if spec["aggregation"] == "arithmetic_mean":
        return sum(values) / len(values)
    if spec["aggregation"] == "weighted_sum" and len(values) == 1:
        return values[0]
    raise ValueError(f"Unsupported aggregation for {task}: {spec['aggregation']}")
