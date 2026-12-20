import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture(scope="session")
def synthetic():
    """The synthetic filing: tasks, the same tasks with every table, and its identity pack."""
    return json.loads((ROOT / "examples/synthetic_tasks.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def tok(synthetic):
    from toy_tokenizer import ToyTokenizer
    return ToyTokenizer.for_texts([json.dumps(synthetic)])
