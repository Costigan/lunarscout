from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/numba_horizon/summarize_lighting_audit.py"
SPEC = importlib.util.spec_from_file_location("lighting_audit_summary", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_summary_keeps_sun_and_earth_plane_denominators_separate(tmp_path):
    pixel = {
        "kind": "haven",
        "outcome_verdict": "differs",
        "planes": [
            {"plane": "lit_partial", "stored_vs_reference": 2, "unexplained_vs_reference": 1,
             "steps": 10, "stored_vs_production": 0},
            {"plane": "lit_full", "stored_vs_reference": 1, "unexplained_vs_reference": 0,
             "steps": 10, "stored_vs_production": 0},
            {"plane": "earth_visible", "stored_vs_reference": 4, "unexplained_vs_reference": 3,
             "steps": 10, "stored_vs_production": 0},
        ],
    }
    non_haven = {
        "kind": "non_haven", "outcome_verdict": "match",
        "planes": [
            {"plane": name, "stored_vs_reference": 0, "unexplained_vs_reference": 0,
             "steps": 10, "stored_vs_production": 0}
            for name in ("lit_partial", "lit_full", "earth_visible")
        ],
    }
    source = tmp_path / "audit.json"
    source.write_text(json.dumps({
        "format": "test", "settings": {"window_days": 15}, "seconds": 1.0,
        "horizon": {"pixels": 2}, "pixels": [pixel, non_haven],
    }), encoding="utf-8")

    result = MODULE.summarize(source)

    assert result["planes"]["lit_partial"]["differing_steps"] == 2
    assert result["planes"]["earth_visible"]["differing_steps"] == 4
    assert result["planes"]["earth_visible"]["unexplained_steps_at_0_3deg"] == 3
    assert result["planes"]["earth_visible"]["stored_vs_production_differences"] == 0
    assert result["seed_verdicts"] == {"differs": 1}
    assert result["non_haven_verdicts"] == {"match": 1}
    assert "must not be added" in MODULE.render(result)
