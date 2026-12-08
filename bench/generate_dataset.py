"""Regenerate the benchmark dataset. Deterministic for a given seed.

uv run python bench/generate_dataset.py --seed 20261208 --count 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orchestrator.tasks import generate_dataset

OUT = Path(__file__).resolve().parent / "dataset" / "tasks.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    data = generate_dataset(a.seed, a.count)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=1) + "\n")
    sizes = [len(t["nodes"]) for t in data["tasks"]]
    print(
        f"wrote {a.out} seed={a.seed} tasks={len(sizes)} nodes min={min(sizes)} max={max(sizes)} "
        f"total={sum(sizes)}"
    )


if __name__ == "__main__":
    main()
