# Safe-haven lighting audit: plane-separated impact summary

## Project acceptance criteria

The project targets 99% of all pixel-hours within 5% relative Sun-fraction error and 95% of sensitive pixel-hours within five percentage points. Candidate horizon-generation wall time must be less than 2.0 times the current algorithm on identical inputs and hardware. The representative sample and the target assessments appear in the [statistical lighting audit](horizon-lighting-accuracy-audit.md).

This is a reproducible re-analysis of the pre-existing `lighting_check.json`; it is not a new fitted-ray or policy-comparison run.
The source audit recomputed lighting with the same Sun/Earth vectors, two-hour time grid, thresholds, and stage-2 rules, then compared its independent direct-ray horizons with the production horizons and stored bits.

Source: `/e/lunar_analyst_scenarios/70south/safe_havens/lighting_check/lighting_check.json`. It checked 40 haven seeds and 8 neighboring non-havens (48 pixels total) over 15.0 days either side of each outage. The raw audit took 627.7 s.

## Lighting-plane differences

| Plane | Pixels with any differing step / pixels | Differing steps / steps compared | Unexplained at 0.3° | Stored vs production differences |
|---|---:|---:|---:|---:|
| Sun fraction ≥ 0.2 | 26 / 48 | 92 / 22377 | 21 | 0 |
| Sun fraction ≈ 1 | 25 / 48 | 123 / 22377 | 11 | 0 |
| Earth clearance ≥ 2° | 25 / 48 | 149 / 22377 | 66 | 0 |

Stored bits reproduce production lighting exactly in all three planes. The differences above arise only in production-horizon versus independent-reference comparisons. Plane counts overlap by pixel and time and must not be added to estimate unique affected times.

## Haven outcomes

Among 40 seeds: 6 `differs`, 15 `match`, 19 `within_tolerance`. All 8 checked non-havens remained non-havens.

The original audit reports six seed outcomes as `differs`; two consequential cases were Earth-elevation grazing the 2° clearance threshold. The others include Sun-shadow score or outage-timing changes. Earth outage effects and Sun-only shadow duration must therefore remain separate in any prevalence estimate.

## Scope and inference limits

This is a targeted safe-haven seed sample with nearby non-havens, not a probability sample of map pixels or pixel-times. The counts do not estimate map-wide prevalence. The audit window is local to each sampled outage; it does not measure full-year visible fraction, eight-year maximum shadow duration, or rover endurance. No confidence interval or stratum-weighted rate is supported by this sample.

The upper-right edge audit in the existing section 16 reports 31/48 lighting reproductions within 0.3° and 25/40 seeds preserving their score, with a 0.41° median horizon discrepancy and 8.6° maximum. Its sample is also candidate-haven enriched. The known hierarchy experiment found terminal sampling effective on a rugged real patch, and adaptive-plus-terminal lowered that experiment's mean error from 0.03933° to 0.00164° at 2.14× logical reads, but it used straight rays and did not compute downstream products.

## Decision

Do not start GPU benchmarking or horizon regeneration from this evidence alone. The CPU prototype's adaptive-plus-terminal policy is the first policy worth taking into fitted-ray CPU validation; terminal handling alone has little effect on some hidden interior crests. Before GPU work, reproduce the three named failures with production subpatch interpolation and all DEM passes, then rerun Sun-only and Earth-only downstream timelines against the same geometry. General hidden-crest detection should remain a separate pyramid-bound study: the interval-bound experiment recovered the synthetic midrange hidden peak but cost 19.16× baseline logical reads on the rugged real patch and left some bounds unresolved at the subdivision floor.

## Outstanding validation

This supplement does not fulfill the next fitted-ray validation phase. It does not include the three named pixel/bin cases, direct-vector-versus-fitted geometry residuals, pass handoff accounting, representative stratified map sampling, or policy-specific light-store/safe-haven products. Consequently it makes no claim that a candidate stepping policy improves mission-level outcomes or establishes prevalence.
