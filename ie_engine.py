import csv
import math
from datetime import datetime
from pathlib import Path

from scipy.optimize import minimize


STATIONS = ("Receiving", "Inspection", "Refurbish", "Dispatch")
EXPECTED_COLUMNS = {
    "return_id",
    "timestamp",
    "category",
    "item_value_inr",
    "return_reason",
    "customer_note",
    "inspection_mins",
    "refurb_mins",
    "true_disposition",
}
FIXED_PROCESSING_MINS = {"Receiving": 2.0, "Dispatch": 3.0}
DEFAULT_WORKERS = {station: 3 for station in STATIONS}
DEFAULT_OPERATING_HOURS_PER_DAY = 16.0
DATA_FILE = Path(__file__).with_name("returns_data.csv")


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
        for row in reader:
            rows.append(
                {
                    **row,
                    "timestamp": datetime.fromisoformat(row["timestamp"]),
                    "inspection_mins": float(row["inspection_mins"]),
                    "refurb_mins": float(row["refurb_mins"]),
                }
            )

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
    """Return minutes per handled box at each station.

    Refurbish time is averaged only over records with positive processing time,
    since direct-restock and scrapped returns do not enter that station.
    """
    refurb_times = [row["refurb_mins"] for row in rows if row["refurb_mins"] > 0]
    if not refurb_times:
        raise ValueError("No positive refurb_mins values found in the dataset")

    return {
        "Receiving": FIXED_PROCESSING_MINS["Receiving"],
        "Inspection": sum(row["inspection_mins"] for row in rows) / len(rows),
        "Refurbish": sum(refurb_times) / len(refurb_times),
        "Dispatch": FIXED_PROCESSING_MINS["Dispatch"],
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


def calculate_station_metrics(
    workers_per_station,
    csv_path=DATA_FILE,
    operating_hours_per_day=DEFAULT_OPERATING_HOURS_PER_DAY,
):
    """Calculate capacity, utilization, Little's Law WIP, and lead time."""
    workers = _validate_workers(workers_per_station)
    rows = load_returns_data(csv_path)
    arrival_rate = calculate_arrival_rate(rows, operating_hours_per_day)
    average_times = calculate_average_processing_times(rows)
    refurb_fraction = sum(row["refurb_mins"] > 0 for row in rows) / len(rows)

    station_arrivals = {
        "Receiving": arrival_rate,
        "Inspection": arrival_rate,
        "Refurbish": arrival_rate * refurb_fraction,
        "Dispatch": arrival_rate,
    }
    station_results = {}
    for station in STATIONS:
        station_arrival = station_arrivals[station]
        service_time = average_times[station]
        capacity, utilization, wip, lead_time = _erlang_c_metrics(
            station_arrival, service_time, workers[station]
        )
        station_results[station] = {
            "workers": workers[station],
            "arrival_rate_boxes_per_hour": station_arrival,
            "average_processing_mins": service_time,
            "capacity_boxes_per_hour": capacity,
            "utilization_pct": utilization * 100.0,
            "wip_boxes": wip,
            "lead_time_hours": lead_time,
        }

    bottleneck = max(
        STATIONS,
        key=lambda station: station_results[station]["utilization_pct"],
    )
    total_lead_time = sum(
        station_results[station]["lead_time_hours"]
        * (refurb_fraction if station == "Refurbish" else 1.0)
        for station in STATIONS
    )
    total_wip = sum(
        station_results[station]["wip_boxes"] for station in STATIONS
    )

    return {
        "arrival_rate_boxes_per_hour": arrival_rate,
        "operating_hours_per_day": operating_hours_per_day,
        "observed_span_days": (
            max(row["timestamp"] for row in rows)
            - min(row["timestamp"] for row in rows)
        ).total_seconds()
        / 86400.0,
        "average_processing_mins": average_times,
        "refurbish_fraction": refurb_fraction,
        "stations": station_results,
        "primary_bottleneck_station": bottleneck,
        "total_lead_time_hours": total_lead_time,
        "total_wip_boxes": total_wip,
    }


def optimize_staffing(
    total_workers=12,
    csv_path=DATA_FILE,
    operating_hours_per_day=DEFAULT_OPERATING_HOURS_PER_DAY,
    max_workers_per_station: int = 20,
):
    """Minimize the highest station utilization with integer worker counts.

    A continuous SLSQP solution guides the search; all feasible integer
    allocations are then evaluated so the returned staffing is exact for the
    stated objective.
    """
    if isinstance(total_workers, bool) or int(total_workers) != total_workers:
        raise ValueError("total_workers must be a whole number")
    total_workers = int(total_workers)
    if total_workers < len(STATIONS):
        raise ValueError(f"At least {len(STATIONS)} workers are required")
    if (
        isinstance(max_workers_per_station, bool)
        or int(max_workers_per_station) != max_workers_per_station
        or max_workers_per_station < 1
    ):
        raise ValueError("max_workers_per_station must be a positive whole number")
    max_workers_per_station = int(max_workers_per_station)
    if total_workers > len(STATIONS) * max_workers_per_station:
        raise ValueError(
            "total_workers cannot exceed the combined per-station worker limit"
        )

    rows = load_returns_data(csv_path)
    arrival_rate = calculate_arrival_rate(rows, operating_hours_per_day)
    average_times = calculate_average_processing_times(rows)
    refurb_fraction = sum(row["refurb_mins"] > 0 for row in rows) / len(rows)
    station_arrivals = (
        arrival_rate,
        arrival_rate,
        arrival_rate * refurb_fraction,
        arrival_rate,
    )
    load_coefficients = [
        station_arrivals[index] * average_times[station] / 60.0
        for index, station in enumerate(STATIONS)
    ]

    def objective(values):
        return values[-1]

    constraints = [
        {"type": "eq", "fun": lambda values: sum(values[:4]) - total_workers}
    ]
    for index, coefficient in enumerate(load_coefficients):
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda values, i=index, load=coefficient: (
                    values[4] - load / values[i]
                ),
            }
        )

    initial = [total_workers / len(STATIONS)] * len(STATIONS)
    initial.append(max(load_coefficients) / initial[0])
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[
            (1.0, float(max_workers_per_station))
        ] * len(STATIONS) + [(0.0, None)],
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"SciPy staffing optimization failed: {result.message}")

    def allocations(remaining, stations_left, prefix=()):
        if stations_left == 1:
            if remaining <= max_workers_per_station:
                yield prefix + (remaining,)
            return
        min_count = max(
            1, remaining - max_workers_per_station * (stations_left - 1)
        )
        max_count = min(max_workers_per_station, remaining - stations_left + 1)
        for count in range(min_count, max_count + 1):
            yield from allocations(
                remaining - count, stations_left - 1, prefix + (count,)
            )

    def allocation_score(allocation):
        utilizations = [
            coefficient / allocation[index]
            for index, coefficient in enumerate(load_coefficients)
        ]
        return max(utilizations), sum(utilizations), allocation

    best_allocation = min(
        allocations(total_workers, len(STATIONS)), key=allocation_score
    )
    return dict(zip(STATIONS, best_allocation))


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
