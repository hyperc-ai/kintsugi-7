import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
MODEL = os.environ.get("KINTSUGI_MODEL", "hyperc/kintsugi-7")  # a local folder works as well


@pytest.fixture(scope="session")
def model():
    from kintsugi import Kintsugi

    try:
        return Kintsugi.from_pretrained(MODEL)
    except Exception as e:  # no network, no access
        if "KINTSUGI_MODEL" in os.environ:
            raise
        pytest.skip(f"the released weights are not reachable: {type(e).__name__}")


@pytest.fixture(scope="session")
def market():
    from markets import make

    return make("hidden", 5000)
