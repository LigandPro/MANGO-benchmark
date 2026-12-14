"""Isolated PyTDC interpreter. Stdout carries one score per line."""

import hashlib
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

ASSETS = {
    "DRD2": "ef1f00e47d5e4670a45b0a4178db3c41b2e1aa9dad7113ac9d0f58e3f9d67532",
    "GSK3B": "d3a20701b80e5179c88c3ad4dc3483dd7ab35c50dc055c6773a7f5b63e89b6d5",
    "JNK3": "cde8576fb4fa3f60b9f258ff9cf1b9ff346eb50d196d5cbbe25965efc1864889",
}


def main():
    name = sys.argv[1]
    root = Path(os.environ.get("TDC_CACHE_DIR", Path.home() / "tdc_oracle_cache"))
    directory = root / name.lower()
    model = directory / "oracle" / f"{name.lower()}_current.pkl"
    if not model.is_file() or hashlib.sha256(model.read_bytes()).hexdigest() != ASSETS[name]:
        raise ValueError(f"Expected the archived PyTDC model at {model}. See README.")
    os.chdir(directory)
    with redirect_stdout(sys.stderr):
        from tdc import Oracle

        oracle = Oracle(name=name)
    for line in sys.stdin:
        with redirect_stdout(sys.stderr):
            value = float(oracle(line.strip()))
        print(value, flush=True)


if __name__ == "__main__":
    main()
