"""Check consecutive GPU handoffs and the edge-post convention in the simulator."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

from lunarscout.errors import HorizonGenerationError
from lunarscout._numba_horizon.cuda_backend import (
    _CANDIDATE_FAILURE_BASE, _CANDIDATE_FAILURE_STRIDE, _CANDIDATE_FAILURE_UNIT, _HANDOFF_TAIL,
)
from lunarscout._numba_horizon.cuda_horizon_handoff import _check_handoff_failures
from lunarscout._numba_horizon.geometry import local_projection


def test_three_dem_handoff_matches_independent_projected_crossings():
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "numba_horizon"
    program = """
from numba import cuda
from benchmark_dem_handoff import smoke

result = smoke(cuda, simulator=True)
assert result["dem_passes"] == 3
assert result["crossings_metres"][0] < 40 < result["crossings_metres"][1]
"""
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", NUMBA_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join((str(scripts), os.environ.get("PYTHONPATH", ""))))
    completed = subprocess.run([sys.executable, "-c", program], env=env,
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_supplemental_prefix_preserves_fitted_maxima_and_crosses_dem():
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "numba_horizon"
    program = """
from numba import cuda
from benchmark_supplemental_prefix import smoke

result = smoke(cuda, simulator=True)
assert result["existing_maxima_preserved"] == 31
"""
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", NUMBA_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join((str(scripts), os.environ.get("PYTHONPATH", ""))))
    completed = subprocess.run([sys.executable, "-c", program], env=env,
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_prefix_replacement_can_recover_culled_terrain_without_changing_control():
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "numba_horizon"
    program = """
from numba import cuda
from benchmark_prefix_replacement import smoke

result = smoke(cuda)
assert 0 < result["post_40_slope"] < result["recovered_slope"] < result["control_slope"]
assert result["additional_samples"] > 0
"""
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", NUMBA_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join((str(scripts), os.environ.get("PYTHONPATH", ""))))
    completed = subprocess.run([sys.executable, "-c", program], env=env,
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_antipodal_projection_marks_observer_outside():
    matrix = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [0, 0, 0]])
    frames = np.array([[0., 0, -1, 1, 0, 0, 0, 1, 0]])
    with np.errstate(all="raise"):
        coefficients, anchors = local_projection(matrix, frames)
    np.testing.assert_array_equal(anchors, [[0, 0]])
    assert np.isnan(coefficients[0, :2]).all()


def test_handoff_guard_reports_specific_stage_and_ray():
    slopes = np.full((4, 8), -np.inf, np.float32)
    slopes[3, 5] = (_CANDIDATE_FAILURE_BASE
                   + (2*_CANDIDATE_FAILURE_STRIDE + _HANDOFF_TAIL)*_CANDIDATE_FAILURE_UNIT)
    with pytest.raises(HorizonGenerationError) as raised:
        _check_handoff_failures(slopes, tile_column=128, tile_row=256, tile_width=2)
    assert raised.value.code == "horizon_handoff_step_limit_exceeded"
    assert raised.value.details["examples"] == [
        dict(row=257, column=129, azimuth_bin=5, dem_pass=2, stage="exit_bridge"),
    ]
