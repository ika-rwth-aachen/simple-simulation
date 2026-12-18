import json

import numpy as np
import pytest

from test.regression import CASES, reference_file, run_case

# The runs are reproducible on one machine. The tolerance leaves room for other CPUs.
TOLERANCE = 1e-4


@pytest.mark.parametrize("name", CASES)
def test_run_matches_reference(name: str):
    reference = json.loads(reference_file(name).read_text())
    run = run_case(name)

    assert run["termination_reason"] == reference["termination_reason"]
    assert run["termination_time_step"] == reference["termination_time_step"]
    assert run["dhw_min"] == pytest.approx(reference["dhw_min"], abs=TOLERANCE)
    np.testing.assert_allclose(run["ego"], reference["ego"], rtol=0, atol=TOLERANCE)
