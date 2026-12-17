import csv
import hashlib
import math
from datetime import datetime
from pathlib import Path

STATIONS = ("Receiving", "Inspection", "Refurbish", "Dispatch")
EXPECTED_COLUMNS = {
    "return_id",
    "timestamp",
    "flow_type",
    "category",
    "payment_mode",
    "city_tier",
    "return_reason",
    "customer_note",
    "item_value_inr",
    "unit_weight_kg",
    "origin_state",
    "destination_state",
    "origin_distance_km",
    "condition_grade",
    "is_compact_eligible",
    "is_festive_eligible",
    "is_b2b_eligible",
    "base_cycle_cost_inr",
    "rto_loss_inr",
    "receiving_min",
    "inspection_min",
    "refurbish_min",
    "dispatch_min",
    "disposition",
}
DEFAULT_WORKERS = {station: 3 for station in STATIONS}
DEFAULT_OPERATING_HOURS_PER_DAY = 16.0
DATA_FILE = Path(__file__).with_name("returns_data.csv")
UPI_RESERVE_PAY_MAX_INR = 10_000.0
LOCAL_B2B_TRANSFER_COST_INR = 40.0
B2B_HUB_QC_COST_INR = 15.0
HOURLY_LABOR_COST_PER_WORKER_INR = 250.0
ANNUAL_OPERATING_HOURS = DEFAULT_OPERATING_HOURS_PER_DAY * 365
DEFAULT_PILOT_ASSUMPTIONS = {
    "pillar_1_mismatch_drop_pct": 30.0,
    "pillar_2_cod_rto_cut_pct": 18.0,
    "pillar_4_dark_store_cost_target_inr": 180.0,
    "pillar_5_cost_per_km_inr": 0.06,
}
INVENTORY_RECOVERY_RATES = {
    "Restock": 1.0,
    "Refurbish": 0.70,
    "Liquidate": 0.30,
    "Scrap": 0.0,
}


def load_returns_data(csv_path=DATA_FILE):
    """Load the return records and validate the columns used by this engine."""
    with open(csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        columns = set(reader.fieldnames or [])
        missing = EXPECTED_COLUMNS - columns
        if missing:
            raise ValueError(
                "returns_data.csv is missing required columns: "
                + ", ".join(sorted(missing))
            )

        rows = []
        float_columns = (
            "item_value_inr",
            "unit_weight_kg",
            "origin_distance_km",
            "base_cycle_cost_inr",
            "receiving_min",
            "inspection_min",
            "refurbish_min",
            "dispatch_min",
        )
        for line_number, row in enumerate(reader, start=2):
            try:
                parsed = {
                    **row,
                    "timestamp": datetime.fromisoformat(row["timestamp"]),
                    **{name: float(row[name]) for name in float_columns},
                    "rto_loss_inr": (
                        float(row["rto_loss_inr"])
                        if row["rto_loss_inr"].strip()
                        else None
                    ),
                }
                for name in (
                    "is_compact_eligible",
                    "is_festive_eligible",
                    "is_b2b_eligible",
                ):
                    value = row[name].strip().lower()
                    if value not in ("true", "false"):
                        raise ValueError(f"{name} must be True or False")
                    parsed[name] = value == "true"
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid value in returns_data.csv at row {line_number}: "
                    f"{error}"
                ) from error

            if parsed["flow_type"] not in ("RTO", "Customer Return"):
                raise ValueError(
                    f"Invalid flow_type at row {line_number}: "
                    f"{parsed['flow_type']}"
                )
            if parsed["disposition"] not in INVENTORY_RECOVERY_RATES:
                raise ValueError(
                    f"Invalid disposition at row {line_number}: "
                    f"{parsed['disposition']}"
                )
            if parsed["flow_type"] == "RTO":
                if parsed["rto_loss_inr"] is None:
                    raise ValueError(
                        f"RTO row {line_number} is missing rto_loss_inr"
                    )
                if parsed["refurbish_min"] != 0:
                    raise ValueError(
                        f"RTO row {line_number} must bypass Refurbish"
                    )
            elif parsed["rto_loss_inr"] is not None:
                raise ValueError(
                    f"Customer Return row {line_number} must not set rto_loss_inr"
                )
            rows.append(parsed)

    if not rows:
        raise ValueError("returns_data.csv contains no return records")
    return rows


def calculate_arrival_rate(
    rows, operating_hours_per_day=DEFAULT_OPERATING_HOURS_PER_DAY
):
    """Return all-return arrivals per operating hour over the observed span."""
    if operating_hours_per_day <= 0:
        raise ValueError("operating_hours_per_day must be greater than zero")

    timestamps = [row["timestamp"] for row in rows]
    span_days = (max(timestamps) - min(timestamps)).total_seconds() / 86400.0
    if span_days <= 0:
        raise ValueError("At least two distinct timestamps are required")

    return len(rows) / (span_days * operating_hours_per_day)


def calculate_average_processing_times(rows):
    """Return row-weighted service minutes for records visiting each station."""
    refurb_times = [
        row["refurbish_min"]
        for row in rows
        if row["refurbish_min"] > 0
    ]

    return {
        "Receiving": sum(row["receiving_min"] for row in rows) / len(rows),
        "Inspection": sum(row["inspection_min"] for row in rows) / len(rows),
        "Refurbish": (
            sum(refurb_times) / len(refurb_times) if refurb_times else 0.0
        ),
        "Dispatch": sum(row["dispatch_min"] for row in rows) / len(rows),
    }


def _validate_pilot_assumptions(pilot_assumptions):
    assumptions = {**DEFAULT_PILOT_ASSUMPTIONS, **(pilot_assumptions or {})}
    for key in (
        "pillar_1_mismatch_drop_pct",
        "pillar_2_cod_rto_cut_pct",
    ):
        value = assumptions[key]
        if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"{key} must be between 0 and 100")
    for key in (
        "pillar_4_dark_store_cost_target_inr",
        "pillar_5_cost_per_km_inr",
    ):
        value = assumptions[key]
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative")
    return assumptions


def _row_id_order(row, pillar_number):
    key = f"{pillar_number}:{row['return_id']}".encode("utf-8")
    return hashlib.sha256(key).hexdigest()


def calculate_bottleneck_pressure(
    utilization_pct: float,
    queue_boxes: float,
    workers: int,
    w_util: float = 0.60,
    w_queue: float = 0.40,
) -> float:
    rho = utilization_pct / 100.0
    if rho >= 1.0 or queue_boxes == float("inf"):
        return float("inf")
    if rho <= 0.0:
        return 0.0
    q_pressure = queue_boxes / (queue_boxes + max(1, workers))
    return 100.0 * (w_util * rho + w_queue * q_pressure)


def select_primary_bottleneck(stations_metrics: dict) -> str:
    return max(
        stations_metrics,
        key=lambda station: (
            stations_metrics[station]["utilization_pct"] >= 100.0,
            stations_metrics[station]["bottleneck_pressure_index"],
            stations_metrics[station]["utilization_pct"],
        ),
    )


def _calculate_metrics_for_rows(
    workers_per_station,
    rows,
    arrival_rate,
    fallback_processing_times=None,
):
    workers = _validate_workers(workers_per_station)
    if rows:
        average_times = calculate_average_processing_times(rows)
        refurbish_fraction = sum(
            row["refurbish_min"] > 0 for row in rows
        ) / len(rows)
    else:
        average_times = dict(fallback_processing_times or {})
        refurbish_fraction = 0.0

    station_arrivals = {
        "Receiving": arrival_rate,
        "Inspection": arrival_rate,
        "Refurbish": arrival_rate * refurbish_fraction,
        "Dispatch": arrival_rate,
    }
    station_results = {}
    for station in STATIONS:
        service_time = average_times.get(station, 0.0)
        service_metrics = _station_queue_metrics(
            station_arrivals[station],
            service_time,
            workers[station],
            station,
        )
        station_results[station] = {
            "workers": workers[station],
            "arrival_rate_boxes_per_hour": station_arrivals[station],
            "average_processing_mins": service_time,
            **service_metrics,
        }

    bottleneck = select_primary_bottleneck(station_results)
    total_lead_time = sum(
        station_results[station]["lead_time_hours"]
        * (refurbish_fraction if station == "Refurbish" else 1.0)
        for station in STATIONS
    )
    return {
        "arrival_rate_boxes_per_hour": arrival_rate,
        "average_processing_mins": average_times,
        "refurbish_fraction": refurbish_fraction,
        "stations": station_results,
        "primary_bottleneck_station": bottleneck,
        "peak_bottleneck_pressure_index": station_results[bottleneck][
            "bottleneck_pressure_index"
        ],
        "total_lead_time_hours": total_lead_time,
        "total_wip_boxes": sum(
            station["wip_boxes"] for station in station_results.values()
        ),
    }


def _row_baseline_recovered_value(row):
    return row["item_value_inr"] * INVENTORY_RECOVERY_RATES[row["disposition"]]


def simulate_returnshield_interventions(
    rows,
    workers_per_station,
    volume_multiplier=1.0,
    pillar_flags=None,
    pilot_assumptions=None,
    operating_hours_per_day=DEFAULT_OPERATING_HOURS_PER_DAY,
):
    """Apply active pillars to eligible CSV rows and return metrics plus audit."""
    if not rows:
        raise ValueError("At least one return record is required")
    if not math.isfinite(volume_multiplier) or volume_multiplier < 0:
        raise ValueError("volume_multiplier must be finite and non-negative")
    if operating_hours_per_day <= 0:
        raise ValueError("operating_hours_per_day must be greater than zero")

    workers = _validate_workers(workers_per_station)
    assumptions = _validate_pilot_assumptions(pilot_assumptions)
    flags = {
        pillar: bool((pillar_flags or {}).get(pillar, False))
        for pillar in range(1, 6)
    }
    baseline_arrival_rate = (
        calculate_arrival_rate(rows, operating_hours_per_day) * volume_multiplier
    )
    baseline_metrics = _calculate_metrics_for_rows(
        workers, rows, baseline_arrival_rate
    )

    predicates = {
        1: lambda row: row["return_reason"] == "Fit / Size Mismatch",
        2: lambda row: (
            row["payment_mode"] == "COD"
            and row["flow_type"] == "RTO"
            and row["item_value_inr"] <= UPI_RESERVE_PAY_MAX_INR
        ),
        3: lambda row: (
            row["is_festive_eligible"]
            and row["flow_type"] == "Customer Return"
        ),
        4: lambda row: row["is_compact_eligible"],
        5: lambda row: row["is_b2b_eligible"],
    }
    reduction_rates = {
        1: assumptions["pillar_1_mismatch_drop_pct"] / 100.0,
        2: assumptions["pillar_2_cod_rto_cut_pct"] / 100.0,
    }
    removed_by = {}
    pillar_audit = {}

    for pillar in range(1, 6):
        eligible_rows = [row for row in rows if predicates[pillar](row)]
        remaining_eligible = [
            row for row in eligible_rows if row["return_id"] not in removed_by
        ]
        eliminated = []
        actioned = []
        if pillar in (1, 2):
            if flags[pillar]:
                desired_count = int(
                    math.floor(
                        len(eligible_rows) * reduction_rates[pillar] + 0.5
                    )
                )
                eliminated = sorted(
                    remaining_eligible,
                    key=lambda row: _row_id_order(row, pillar),
                )[:desired_count]
                for row in eliminated:
                    removed_by[row["return_id"]] = pillar
                actioned = eliminated
        elif flags[pillar]:
            actioned = remaining_eligible

        pillar_audit[pillar] = {
            "eligible_rows": len(eligible_rows),
            "eligible_after_prior_pillars": len(remaining_eligible),
            "actioned_rows": len(actioned),
            "eliminated_rows": len(eliminated),
            "eligible_return_ids": [
                row["return_id"] for row in eligible_rows
            ],
            "actioned_return_ids": [
                row["return_id"] for row in actioned
            ],
            "eliminated_return_ids": [
                row["return_id"] for row in eliminated
            ],
            "eligible_item_value_inr": sum(
                row["item_value_inr"] for row in eligible_rows
            ),
            "actioned_item_value_inr": sum(
                row["item_value_inr"] for row in actioned
            ),
            "eliminated_item_value_inr": sum(
                row["item_value_inr"] for row in eliminated
            ),
        }

    rows_after = [
        row for row in rows if row["return_id"] not in removed_by
    ]
    after_arrival_rate = (
        baseline_arrival_rate * len(rows_after) / len(rows)
    )
    after_metrics = _calculate_metrics_for_rows(
        workers,
        rows_after,
        after_arrival_rate,
        fallback_processing_times=baseline_metrics["average_processing_mins"],
    )
    before_service_times = calculate_average_processing_times(rows)
    after_service_times = (
        calculate_average_processing_times(rows_after)
        if rows_after
        else {station: 0.0 for station in STATIONS}
    )

    before_cycle_cost = sum(row["base_cycle_cost_inr"] for row in rows)
    before_rto_loss = sum(
        row["rto_loss_inr"] or 0.0
        for row in rows
        if row["flow_type"] == "RTO"
    )
    after_cycle_cost = 0.0
    after_rto_loss = 0.0
    for row in rows_after:
        cost = row["base_cycle_cost_inr"]
        if row["return_id"] in pillar_audit[4]["actioned_return_ids"]:
            cost = min(
                cost, assumptions["pillar_4_dark_store_cost_target_inr"]
            )
        after_cycle_cost += cost
        after_rto_loss += row["rto_loss_inr"] or 0.0

    pillar_1_2_savings = {}
    for pillar in (1, 2):
        eliminated_ids = set(pillar_audit[pillar]["eliminated_return_ids"])
        eliminated_rows = [
            row for row in rows if row["return_id"] in eliminated_ids
        ]
        cost_saving = sum(
            row["base_cycle_cost_inr"]
            + (row["rto_loss_inr"] or 0.0)
            for row in eliminated_rows
        )
        pillar_1_2_savings[pillar] = {
            "cycle_cost_savings_inr": sum(
                row["base_cycle_cost_inr"] for row in eliminated_rows
            ),
            "rto_loss_savings_inr": sum(
                row["rto_loss_inr"] or 0.0 for row in eliminated_rows
            ),
            "sample_total_savings_inr": cost_saving,
            "hourly_savings_inr": (
                baseline_arrival_rate * cost_saving / len(rows)
            ),
        }

    dark_store_rows = [
        row
        for row in rows_after
        if row["return_id"] in pillar_audit[4]["actioned_return_ids"]
    ]
    dark_store_savings = sum(
        row["base_cycle_cost_inr"]
        - min(
            row["base_cycle_cost_inr"],
            assumptions["pillar_4_dark_store_cost_target_inr"],
        )
        for row in dark_store_rows
    )
    festive_rows = [
        row
        for row in rows_after
        if row["return_id"] in pillar_audit[3]["actioned_return_ids"]
    ]
    festive_gmv_retained = sum(row["item_value_inr"] for row in festive_rows)
    festive_recovery_uplift = sum(
        row["item_value_inr"] - _row_baseline_recovered_value(row)
        for row in festive_rows
    )
    b2b_rows = [
        row
        for row in rows_after
        if row["return_id"] in pillar_audit[5]["actioned_return_ids"]
    ]
    b2b_savings = sum(
        max(
            0.0,
            row["origin_distance_km"]
            * assumptions["pillar_5_cost_per_km_inr"]
            - LOCAL_B2B_TRANSFER_COST_INR
            - B2B_HUB_QC_COST_INR,
        )
        for row in b2b_rows
    )

    before_recovered = sum(_row_baseline_recovered_value(row) for row in rows)
    after_recovered = sum(
        row["item_value_inr"]
        if row["return_id"] in pillar_audit[3]["actioned_return_ids"]
        else _row_baseline_recovered_value(row)
        for row in rows_after
    )
    before_bleed_per_hour = (
        baseline_arrival_rate * (before_cycle_cost + before_rto_loss) / len(rows)
    )
    after_operating_bleed_per_hour = (
        after_arrival_rate * (after_cycle_cost + after_rto_loss) / len(rows_after)
        if rows_after
        else 0.0
    )
    pillar_5_savings_per_hour = (
        after_arrival_rate * b2b_savings / len(rows_after)
        if rows_after
        else 0.0
    )
    after_bleed_per_hour = max(
        0.0, after_operating_bleed_per_hour - pillar_5_savings_per_hour
    )
    before_recovered_per_hour = baseline_arrival_rate * before_recovered / len(rows)
    after_recovered_per_hour = (
        after_arrival_rate * after_recovered / len(rows_after)
        if rows_after
        else 0.0
    )
    recovery_uplift_per_hour = (
        after_recovered_per_hour - before_recovered_per_hour
    )
    hourly_savings = (
        before_bleed_per_hour
        - after_bleed_per_hour
        + recovery_uplift_per_hour
    )

    pillar_audit[1]["savings"] = pillar_1_2_savings[1]
    pillar_audit[2]["savings"] = pillar_1_2_savings[2]
    pillar_audit[3]["savings"] = {
        "gmv_retained_inr": festive_gmv_retained,
        "recovered_value_uplift_inr": festive_recovery_uplift,
        "hourly_recovered_value_uplift_inr": (
            after_arrival_rate * festive_recovery_uplift / len(rows_after)
            if rows_after
            else 0.0
        ),
    }
    pillar_audit[4]["savings"] = {
        "cycle_cost_savings_inr": dark_store_savings,
        "hourly_savings_inr": (
            after_arrival_rate * dark_store_savings / len(rows_after)
            if rows_after
            else 0.0
        ),
        "target_cost_inr": assumptions[
            "pillar_4_dark_store_cost_target_inr"
        ],
    }
    pillar_audit[5]["savings"] = {
        "net_b2b_savings_inr": b2b_savings,
        "hourly_savings_inr": pillar_5_savings_per_hour,
        "cost_per_km_inr": assumptions["pillar_5_cost_per_km_inr"],
    }

    audit_summary = {
        "dataset_rows": len(rows),
        "baseline_rows": len(rows),
        "after_rows": len(rows_after),
        "unique_eliminated_rows": len(removed_by),
        "unique_eliminated_return_ids": list(removed_by),
        "baseline_arrival_rate_boxes_per_hour": baseline_arrival_rate,
        "after_arrival_rate_boxes_per_hour": after_arrival_rate,
        "baseline_weighted_station_service_times_mins": before_service_times,
        "after_weighted_station_service_times_mins": after_service_times,
        "station_service_times_mins": {
            station: {
                "baseline": before_service_times[station],
                "after": after_service_times[station],
            }
            for station in STATIONS
        },
        "pillars": {
            f"pillar_{pillar}": details
            for pillar, details in pillar_audit.items()
        },
        "pilot_assumptions": assumptions,
        "up_front_b2b_transfer_and_qc_cost_inr": (
            LOCAL_B2B_TRANSFER_COST_INR + B2B_HUB_QC_COST_INR
        ),
    }
    financial_metrics = {
        "hourly_labor_cost_inr": (
            sum(workers.values()) * HOURLY_LABOR_COST_PER_WORKER_INR
        ),
        "before_recovered_inventory_value_per_hour": (
            before_recovered_per_hour
        ),
        "recovered_inventory_value_per_hour": after_recovered_per_hour,
        "inventory_recovery_uplift_per_hour": recovery_uplift_per_hour,
        "festive_gmv_retained_inr_per_sample": festive_gmv_retained,
        "before_bleed_per_hour": before_bleed_per_hour,
        "after_bleed_per_hour": after_bleed_per_hour,
        "pillar_5_haul_savings_per_hour": pillar_5_savings_per_hour,
        "hourly_savings": hourly_savings,
        "annualized_savings_inr": hourly_savings * ANNUAL_OPERATING_HOURS,
    }
    audit_summary["financials"] = financial_metrics
    return {
        "before": baseline_metrics,
        "after": after_metrics,
        "before_arrival_rate": baseline_arrival_rate,
        "after_arrival_rate": after_arrival_rate,
        "before_bleed_per_hour": before_bleed_per_hour,
        "after_bleed_per_hour": after_bleed_per_hour,
        "hourly_savings": hourly_savings,
        "rows_after": rows_after,
        "removed_by": removed_by,
        "audit_summary": audit_summary,
        "financial_metrics": financial_metrics,
    }


def _validate_workers(workers_per_station):
    missing = set(STATIONS) - set(workers_per_station)
    if missing:
        raise ValueError(
            "workers_per_station is missing: " + ", ".join(sorted(missing))
        )
    workers = {}
    for station in STATIONS:
        count = workers_per_station[station]
        if isinstance(count, bool) or int(count) != count or count < 1:
            raise ValueError(f"{station} must have at least one whole-number worker")
        workers[station] = int(count)
    return workers


def _erlang_c_metrics(arrival_rate, service_time_mins, workers):
    service_rate_per_worker = 60.0 / service_time_mins
    capacity = workers * service_rate_per_worker
    utilization = arrival_rate / capacity if capacity else math.inf

    if arrival_rate <= 0:
        return capacity, utilization, 0.0, 0.0
    if utilization >= 1.0:
        return capacity, utilization, math.inf, math.inf

    offered_load = arrival_rate / service_rate_per_worker
    terms = [offered_load**n / math.factorial(n) for n in range(workers)]
    last_term = terms[-1]
    tail = last_term / (1.0 - utilization)
    probability_zero = 1.0 / (sum(terms) + tail)
    probability_wait = tail * probability_zero
    wait_hours = probability_wait / (capacity - arrival_rate)
    lead_time_hours = service_time_mins / 60.0 + wait_hours
    wip = arrival_rate * lead_time_hours
    return capacity, utilization, wip, lead_time_hours


def _station_queue_metrics(
    arrival_rate, service_time_mins, workers, station="station"
):
    if service_time_mins <= 0:
        if arrival_rate > 0:
            raise ValueError(
                f"No positive {station} service time is available"
            )
        return {
            "capacity_boxes_per_hour": 0.0,
            "utilization_pct": 0.0,
            "wip_boxes": 0.0,
            "queue_boxes": 0.0,
            "bottleneck_pressure_index": 0.0,
            "lead_time_hours": 0.0,
        }

    capacity, utilization, wip, lead_time = _erlang_c_metrics(
        arrival_rate, service_time_mins, workers
    )
    utilization_pct = utilization * 100.0
    queue_boxes = (
        float("inf")
        if utilization >= 1.0
        else max(0.0, wip - utilization * workers)
    )
    return {
        "capacity_boxes_per_hour": capacity,
        "utilization_pct": utilization_pct,
        "wip_boxes": wip,
        "queue_boxes": queue_boxes,
        "bottleneck_pressure_index": calculate_bottleneck_pressure(
            utilization_pct, queue_boxes, workers
        ),
        "lead_time_hours": lead_time,
    }


def calculate_station_metrics(
    workers_per_station,
    csv_path=DATA_FILE,
    operating_hours_per_day=DEFAULT_OPERATING_HOURS_PER_DAY,
    rows=None,
):
    """Calculate flow-aware capacity, utilization, WIP, and lead time."""
    data_rows = rows if rows is not None else load_returns_data(csv_path)
    if not data_rows:
        raise ValueError("At least one return record is required")
    arrival_rate = calculate_arrival_rate(data_rows, operating_hours_per_day)
    metrics = _calculate_metrics_for_rows(
        workers_per_station, data_rows, arrival_rate
    )
    metrics["operating_hours_per_day"] = operating_hours_per_day
    metrics["observed_span_days"] = (
        max(row["timestamp"] for row in data_rows)
        - min(row["timestamp"] for row in data_rows)
    ).total_seconds() / 86400.0
    return metrics


def optimize_staffing(
    total_workers=12,
    csv_path=DATA_FILE,
    operating_hours_per_day=DEFAULT_OPERATING_HOURS_PER_DAY,
    max_workers_per_station: int = 20,
    rows=None,
    arrival_rate_boxes_per_hour=None,
):
    """Allocate fixed headcount to the station with the worst BPI rank."""
    if isinstance(total_workers, bool) or int(total_workers) != total_workers:
        raise ValueError("total_workers must be a whole number")
    total_workers = int(total_workers)
    if total_workers < len(STATIONS):
        raise ValueError(f"At least {len(STATIONS)} workers are required")
    if (
        isinstance(max_workers_per_station, bool)
        or int(max_workers_per_station) != max_workers_per_station
        or max_workers_per_station < 1
        or max_workers_per_station > 20
    ):
        raise ValueError(
            "max_workers_per_station must be a whole number between 1 and 20"
        )
    max_workers_per_station = int(max_workers_per_station)
    if total_workers > len(STATIONS) * max_workers_per_station:
        raise ValueError(
            "total_workers cannot exceed the combined per-station worker limit"
        )

    rows = rows if rows is not None else load_returns_data(csv_path)
    if not rows:
        raise ValueError("At least one return record is required")
    arrival_rate = (
        calculate_arrival_rate(rows, operating_hours_per_day)
        if arrival_rate_boxes_per_hour is None
        else arrival_rate_boxes_per_hour
    )
    if not math.isfinite(arrival_rate) or arrival_rate < 0:
        raise ValueError("arrival_rate_boxes_per_hour must be non-negative")
    workers = {station: 1 for station in STATIONS}
    for _ in range(total_workers - len(STATIONS)):
        metrics = _calculate_metrics_for_rows(workers, rows, arrival_rate)
        eligible_stations = [
            station
            for station in STATIONS
            if workers[station] < max_workers_per_station
        ]
        if not eligible_stations:
            raise ValueError(
                "total_workers cannot exceed the combined per-station worker limit"
            )
        station = max(
            eligible_stations,
            key=lambda name: (
                metrics["stations"][name]["utilization_pct"] >= 100.0,
                metrics["stations"][name]["bottleneck_pressure_index"],
                metrics["stations"][name]["utilization_pct"],
                metrics["stations"][name]["wip_boxes"],
            ),
        )
        workers[station] += 1
    return workers


def minimum_staffing_for_pressure(
    target_utilization_pct=85.0,
    target_bpi=65.0,
    rows=None,
    arrival_rate_boxes_per_hour=None,
    max_workers_per_station=20,
    csv_path=DATA_FILE,
    operating_hours_per_day=DEFAULT_OPERATING_HOURS_PER_DAY,
):
    """Find each station's minimum staffing to satisfy utilization and BPI."""
    if (
        isinstance(target_utilization_pct, bool)
        or not math.isfinite(target_utilization_pct)
        or not 0 < target_utilization_pct < 100
    ):
        raise ValueError("target_utilization_pct must be between 0 and 100")
    if (
        isinstance(target_bpi, bool)
        or not math.isfinite(target_bpi)
        or not 0 < target_bpi <= 100
    ):
        raise ValueError("target_bpi must be greater than 0 and at most 100")
    if (
        isinstance(max_workers_per_station, bool)
        or int(max_workers_per_station) != max_workers_per_station
        or not 1 <= max_workers_per_station <= 20
    ):
        raise ValueError(
            "max_workers_per_station must be a whole number between 1 and 20"
        )
    max_workers_per_station = int(max_workers_per_station)

    rows = rows if rows is not None else load_returns_data(csv_path)
    if not rows:
        raise ValueError("At least one return record is required")
    arrival_rate = (
        calculate_arrival_rate(rows, operating_hours_per_day)
        if arrival_rate_boxes_per_hour is None
        else arrival_rate_boxes_per_hour
    )
    if not math.isfinite(arrival_rate) or arrival_rate < 0:
        raise ValueError("arrival_rate_boxes_per_hour must be non-negative")
    average_times = calculate_average_processing_times(rows)
    refurb_fraction = sum(
        row["refurbish_min"] > 0 for row in rows
    ) / len(rows)
    station_arrivals = {
        "Receiving": arrival_rate,
        "Inspection": arrival_rate,
        "Refurbish": arrival_rate * refurb_fraction,
        "Dispatch": arrival_rate,
    }

    required_workers = {}
    for station in STATIONS:
        best_metrics = None
        for count in range(1, max_workers_per_station + 1):
            station_metrics = _station_queue_metrics(
                station_arrivals[station],
                average_times[station],
                count,
                station,
            )
            best_metrics = station_metrics
            if (
                station_metrics["utilization_pct"] < target_utilization_pct
                and station_metrics["bottleneck_pressure_index"] < target_bpi
            ):
                required_workers[station] = count
                break
        else:
            best_utilization = best_metrics["utilization_pct"]
            best_bpi = best_metrics["bottleneck_pressure_index"]
            utilization_text = (
                "Unstable"
                if math.isinf(best_utilization)
                else f"{best_utilization:.1f}%"
            )
            bpi_text = (
                "Unstable"
                if math.isinf(best_bpi)
                else f"{best_bpi:.1f}/100"
            )
            raise ValueError(
                f"{station} cannot meet utilization < "
                f"{target_utilization_pct:g}% and BPI < {target_bpi:g}/100 "
                f"with up to {max_workers_per_station} workers "
                f"(best: {utilization_text} utilization, BPI {bpi_text})"
            )
    return required_workers


def minimum_staffing_for_utilization(
    target_utilization_pct=85.0,
    arrival_multiplier=1.0,
    csv_path=DATA_FILE,
    operating_hours_per_day=DEFAULT_OPERATING_HOURS_PER_DAY,
    max_workers_per_station=20,
    rows=None,
    arrival_rate_boxes_per_hour=None,
):
    """Return the smallest per-station staffing that stays below a utilization target."""
    if (
        isinstance(target_utilization_pct, bool)
        or not math.isfinite(target_utilization_pct)
        or not 0 < target_utilization_pct < 100
    ):
        raise ValueError("target_utilization_pct must be between 0 and 100")
    if (
        isinstance(arrival_multiplier, bool)
        or not math.isfinite(arrival_multiplier)
        or arrival_multiplier < 0
    ):
        raise ValueError("arrival_multiplier must be finite and non-negative")
    if (
        isinstance(max_workers_per_station, bool)
        or int(max_workers_per_station) != max_workers_per_station
        or max_workers_per_station < 1
    ):
        raise ValueError("max_workers_per_station must be a positive whole number")
    max_workers_per_station = int(max_workers_per_station)

    rows = rows if rows is not None else load_returns_data(csv_path)
    if not rows:
        raise ValueError("At least one return record is required")
    arrival_rate = (
        calculate_arrival_rate(rows, operating_hours_per_day)
        if arrival_rate_boxes_per_hour is None
        else arrival_rate_boxes_per_hour
    )
    if not math.isfinite(arrival_rate) or arrival_rate < 0:
        raise ValueError("arrival_rate_boxes_per_hour must be non-negative")
    average_times = calculate_average_processing_times(rows)
    refurb_fraction = sum(
        row["refurbish_min"] > 0 for row in rows
    ) / len(rows)
    station_arrivals = {
        "Receiving": arrival_rate,
        "Inspection": arrival_rate,
        "Refurbish": arrival_rate * refurb_fraction,
        "Dispatch": arrival_rate,
    }

    required_workers = {}
    target_fraction = target_utilization_pct / 100.0
    for station in STATIONS:
        offered_load = (
            station_arrivals[station]
            * (1.0 if arrival_rate_boxes_per_hour is not None else arrival_multiplier)
            * average_times[station]
            / 60.0
        )
        count = max(1, math.ceil(offered_load / target_fraction))
        while (
            count <= max_workers_per_station
            and offered_load / count * 100.0 >= target_utilization_pct
        ):
            count += 1
        if count > max_workers_per_station:
            raise ValueError(
                f"{station} requires more than {max_workers_per_station} "
                "workers to get below the utilization target"
            )
        required_workers[station] = count
    return required_workers


def _format_metric(value, suffix=""):
    return "unstable" if math.isinf(value) else f"{value:.2f}{suffix}"


def _print_comparison(baseline, optimized):
    print(f"Arrival rate: {baseline['arrival_rate_boxes_per_hour']:.2f} boxes/hour")
    print(
        f"{'Station':<12} {'Workers (B -> O)':>16} "
        f"{'Capacity/hr (B -> O)':>22} {'Utilization (B -> O)':>22} "
        f"{'WIP (B -> O)':>16}"
    )
    print("-" * 94)
    for station in STATIONS:
        base = baseline["stations"][station]
        opt = optimized["stations"][station]
        print(
            f"{station:<12} "
            f"{base['workers']:>5} -> {opt['workers']:<5} "
            f"{base['capacity_boxes_per_hour']:>7.2f} -> "
            f"{opt['capacity_boxes_per_hour']:>7.2f} "
            f"{base['utilization_pct']:>6.1f}% -> "
            f"{opt['utilization_pct']:>6.1f}% "
            f"{_format_metric(base['wip_boxes']):>6} -> "
            f"{_format_metric(opt['wip_boxes']):>6}"
        )

    print("-" * 94)
    print(
        f"{'Baseline':<12} bottleneck={baseline['primary_bottleneck_station']}, "
        f"lead time={_format_metric(baseline['total_lead_time_hours'], ' hr')}, "
        f"WIP={_format_metric(baseline['total_wip_boxes'])}"
    )
    print(
        f"{'Optimized':<12} bottleneck={optimized['primary_bottleneck_station']}, "
        f"lead time={_format_metric(optimized['total_lead_time_hours'], ' hr')}, "
        f"WIP={_format_metric(optimized['total_wip_boxes'])}"
    )


if __name__ == "__main__":
    baseline_metrics = calculate_station_metrics(DEFAULT_WORKERS)
    optimized_workers = optimize_staffing(total_workers=12)
    optimized_metrics = calculate_station_metrics(optimized_workers)
    _print_comparison(baseline_metrics, optimized_metrics)
