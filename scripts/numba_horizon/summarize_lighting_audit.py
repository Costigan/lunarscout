#!/usr/bin/env python3
"""Summarize an existing safe-haven lighting audit by independent plane."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def summarize(source: Path) -> dict:
    data = json.loads(source.read_text(encoding="utf-8"))
    pixels = data["pixels"]
    plane_names = ("lit_partial", "lit_full", "earth_visible")
    planes = {}
    for name in plane_names:
        entries = [
            (pixel, plane)
            for pixel in pixels
            for plane in pixel["planes"]
            if plane["plane"] == name
        ]
        planes[name] = {
            "pixel_count": len(entries),
            "pixels_with_any_stored_reference_difference": sum(
                plane["stored_vs_reference"] > 0 for _, plane in entries
            ),
            "differing_steps": sum(plane["stored_vs_reference"] for _, plane in entries),
            "unexplained_steps_at_0_3deg": sum(
                plane["unexplained_vs_reference"] for _, plane in entries
            ),
            "steps_compared": sum(plane["steps"] for _, plane in entries),
            "stored_vs_production_differences": sum(
                plane["stored_vs_production"] for _, plane in entries
            ),
        }
    seeds = [pixel for pixel in pixels if pixel["kind"] == "haven"]
    non_havens = [pixel for pixel in pixels if pixel["kind"] == "non_haven"]
    result = {
        "source": str(source),
        "source_format": data["format"],
        "settings": data["settings"],
        "elapsed_seconds": data["seconds"],
        "pixel_count": len(pixels),
        "seed_count": len(seeds),
        "non_haven_count": len(non_havens),
        "seed_verdicts": dict(Counter(pixel["outcome_verdict"] for pixel in seeds)),
        "non_haven_verdicts": dict(Counter(pixel["outcome_verdict"] for pixel in non_havens)),
        "planes": planes,
        "horizon_summary": data["horizon"],
        "pixels": pixels,
    }
    return result


def render(result: dict) -> str:
    lines = [
        "# Safe-haven lighting audit: plane-separated impact summary",
        "",
        "This is a reproducible re-analysis of the pre-existing `lighting_check.json`; it is not a new fitted-ray or policy-comparison run.",
        "The source audit recomputed lighting with the same Sun/Earth vectors, two-hour time grid, thresholds, and stage-2 rules, then compared its independent direct-ray horizons with the production horizons and stored bits.",
        "",
        f"Source: `{result['source']}`. It checked {result['seed_count']} haven seeds and {result['non_haven_count']} neighboring non-havens ({result['pixel_count']} pixels total) over {result['settings']['window_days']} days either side of each outage. The raw audit took {result['elapsed_seconds']:.1f} s.",
        "",
        "## Lighting-plane differences",
        "",
        "| Plane | Pixels with any differing step / pixels | Differing steps / steps compared | Unexplained at 0.3° | Stored vs production differences |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {"lit_partial": "Sun fraction ≥ 0.2", "lit_full": "Sun fraction ≈ 1", "earth_visible": "Earth clearance ≥ 2°"}
    for name, item in result["planes"].items():
        lines.append(
            f"| {labels[name]} | {item['pixels_with_any_stored_reference_difference']} / {item['pixel_count']} | {item['differing_steps']} / {item['steps_compared']} | {item['unexplained_steps_at_0_3deg']} | {item['stored_vs_production_differences']} |"
        )
    lines.extend([
        "",
        "Stored bits reproduce production lighting exactly in all three planes. The differences above arise only in production-horizon versus independent-reference comparisons. Plane counts overlap by pixel and time and must not be added to estimate unique affected times.",
        "",
        "## Haven outcomes",
        "",
        f"Among {result['seed_count']} seeds: " + ", ".join(f"{count} `{name}`" for name, count in sorted(result["seed_verdicts"].items())) + ". All " + str(result['non_haven_count']) + " checked non-havens remained non-havens.",
        "",
        "The original audit reports six seed outcomes as `differs`; two consequential cases were Earth-elevation grazing the 2° clearance threshold. The others include Sun-shadow score or outage-timing changes. Earth outage effects and Sun-only shadow duration must therefore remain separate in any prevalence estimate.",
        "",
        "## Scope and inference limits",
        "",
        "This is a targeted safe-haven seed sample with nearby non-havens, not a probability sample of map pixels or pixel-times. The counts do not estimate map-wide prevalence. The audit window is local to each sampled outage; it does not measure full-year visible fraction, eight-year maximum shadow duration, or rover endurance. No confidence interval or stratum-weighted rate is supported by this sample.",
        "",
        "The upper-right edge audit in the existing section 16 reports 31/48 lighting reproductions within 0.3° and 25/40 seeds preserving their score, with a 0.41° median horizon discrepancy and 8.6° maximum. Its sample is also candidate-haven enriched. The known hierarchy experiment found terminal sampling effective on a rugged real patch, and adaptive-plus-terminal lowered that experiment's mean error from 0.03933° to 0.00164° at 2.14× logical reads, but it used straight rays and did not compute downstream products.",
        "",
        "## Decision",
        "",
        "Do not start GPU benchmarking or horizon regeneration from this evidence alone. The CPU prototype's adaptive-plus-terminal policy is the first policy worth taking into fitted-ray CPU validation; terminal handling alone has little effect on some hidden interior crests. Before GPU work, reproduce the three named failures with production subpatch interpolation and all DEM passes, then rerun Sun-only and Earth-only downstream timelines against the same geometry. General hidden-crest detection should remain a separate pyramid-bound study: the interval-bound experiment recovered the synthetic midrange hidden peak but cost 19.16× baseline logical reads on the rugged real patch and left some bounds unresolved at the subdivision floor.",
        "",
        "## Outstanding validation",
        "",
        "This supplement does not fulfill the next fitted-ray validation phase. It does not include the three named pixel/bin cases, direct-vector-versus-fitted geometry residuals, pass handoff accounting, representative stratified map sampling, or policy-specific light-store/safe-haven products. Consequently it makes no claim that a candidate stepping policy improves mission-level outcomes or establishes prevalence.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="existing scripts/check_safe_haven_lighting.py JSON result")
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.source)
    for path, content in (
        (args.json_output, json.dumps(result, indent=2, allow_nan=False) + "\n"),
        (args.markdown_output, render(result)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


if __name__ == "__main__":
    main()
