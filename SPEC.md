# ReturnShield AI — System Specification

## Objective

Simulate a four-station reverse-logistics warehouse using a reproducible,
row-level synthetic dataset. The dashboard compares baseline operations with
five ReturnShield interventions, exposes editable pilot assumptions and cohort
audits, and offers Gemini-powered package triage and floor recommendations.

## Dataset

`data_gen.py` creates `returns_data.csv` with 2,000 deterministic rows using
seed 2026. Each row represents either an `RTO` or a `Customer Return`; they
are separate cohorts, not synonyms. The CSV includes category, payment mode,
city tier, return reason, item and logistics values, eligibility flags,
condition grade, per-station processing times, and disposition.

The generator comments record the requested external benchmark claims and
their distinct denominators. They are calibration references, not verified
statistics of the synthetic sample. The COD/Prepaid mix, non-Fashion flow
propensities, reason mix, weights, item values, and service times are synthetic
assumptions. Fashion customer-return propensity uses the midpoint of the
requested Unicommerce 20–25% range; non-Fashion categories without a supplied
return rate do not receive an invented customer-return rate. Unopened RTO
rows have zero Refurbish service time.

### CSV columns

- Identity and cohort: `return_id`, `timestamp`, `flow_type`, `category`,
  `payment_mode`, `city_tier`, `return_reason`, `customer_note`
- Item / route: `item_value_inr`, `unit_weight_kg`, `origin_state`,
  `destination_state`, `origin_distance_km`, `condition_grade`
- Eligibility and cost: `is_compact_eligible`, `is_festive_eligible`,
  `is_b2b_eligible`, `base_cycle_cost_inr`, `rto_loss_inr`
- Station service times: `receiving_min`, `inspection_min`, `refurbish_min`,
  `dispatch_min`
- Outcome: `disposition` (`Restock`, `Refurbish`, `Liquidate`, or `Scrap`)

## Warehouse math

The stations are Receiving, Inspection, Refurbish, and Dispatch. The engine
uses row-level mean service times, worker counts, and the scenario's effective
arrival rate to calculate capacity and utilization. Unstable stations at
100% utilization or higher have unbounded modeled WIP and lead time. For
stable stations, Erlang-C estimates queue waiting time and Little's Law
calculates WIP (`L = λW`).

## ReturnShield interventions

`simulate_returnshield_interventions()` returns baseline and after metrics,
the surviving rows, per-pillar row IDs/counts and savings, weighted service
times, and financial metrics. Volume-removal overlaps are assigned once in
priority order (Pillar 1, then Pillar 2); subsequent pillars see remaining
rows. Pillars 3–5 only act on their eligible surviving rows.

1. **Zero-3D Pre-Check:** removes the editable share of
   `return_reason == "Fit / Size Mismatch"` rows.
2. **UPI Lock & Pay:** removes the editable share of COD RTO rows at or below
   the ₹10,000 Reserve Pay eligibility cap.
3. **Festive Lock & Retain:** models full item-value retention for rows marked
   festive-eligible and `Customer Return`; does not remove arrivals.
4. **Dark-Store Rerouting:** applies an editable unit-cost target only to
   compact-eligible rows, capped at each row's baseline cost.
5. **Seller-to-Seller B2B Transfer:** applies to B2B-eligible rows and models
   `max(0, distance_km × editable ₹/km − ₹40 local transfer − ₹15 hub QC)`.

These are pilot scenarios, not measured intervention outcomes. The dashboard
shows every eligible/actioned/eliminated `return_id` and reports sample totals
separately from hourly estimates. It distinguishes user-supplied benchmark
claims from synthetic dataset-derived counts and editable assumptions.

## AI features and deployment

`ai_advisor.py` uses `google-genai` with `gemini-3.5-flash-lite`, reading
`GEMINI_API_KEY` from the process environment before Streamlit secrets. Its
floor-brief prompt receives live metrics and audit counts, and directs the
model to use only numeric facts supplied in the JSON payload. Custom scenario
estimates are bounded by the volume slider and labeled as AI-estimated inputs,
not historical benchmarks; they do not adjust staffing.

The app is built with Streamlit, pandas, SciPy, Plotly, and `google-genai`.
Store API credentials in environment variables or Streamlit secrets, never
in the generated dataset or source code.
