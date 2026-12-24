"""The first hours of the packaged forecast against the expected values."""
from pathlib import Path

import numpy as np
import pytest
import torch

from solace_globe.example import Case
from solace_globe.folder import Folder

ROOT = Path(__file__).resolve().parent.parent
CASE = ROOT / "examples" / "2024-01-07T00"


@pytest.mark.skipif(not (CASE / "expected.npz").exists(), reason="the packaged case is not there")
def test_first_hours_of_the_example():
    f = Folder(ROOT / "model24")
    case = Case(CASE, f)
    withheld = torch.as_tensor(f.table["withheld"])
    for name, flag in (("standard", False), ("without_reanalysis", True)):
        values = case.run(2, flag)[0][:, :, withheld].numpy()
        assert np.abs(values - case.expected(name)[:2]).max() < 0.05, name
