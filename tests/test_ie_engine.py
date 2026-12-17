import math
import unittest

from ie_engine import (
    DEFAULT_WORKERS,
    STATIONS,
    _calculate_metrics_for_rows,
    calculate_bottleneck_pressure,
    calculate_station_metrics,
    minimum_staffing_for_pressure,
    optimize_staffing,
    select_primary_bottleneck,
)


def _station_metrics(utilization_pct, queue_boxes, workers):
    return {
        "utilization_pct": utilization_pct,
        "queue_boxes": queue_boxes,
        "workers": workers,
        "bottleneck_pressure_index": calculate_bottleneck_pressure(
            utilization_pct, queue_boxes, workers
        ),
    }


def _pressure_trap_rows():
    return [
        {
            "receiving_min": 432.0,
            "inspection_min": 45.0,
            "refurbish_min": 0.0,
            "dispatch_min": 1.0,
        }
    ]


class BottleneckPressureTests(unittest.TestCase):
    def test_station_metrics_include_queue_pressure_for_every_station(self):
        metrics = calculate_station_metrics(DEFAULT_WORKERS)

        for station in STATIONS:
            self.assertIn("queue_boxes", metrics["stations"][station])
            self.assertIn(
                "bottleneck_pressure_index",
                metrics["stations"][station],
            )
        self.assertEqual(
            metrics["peak_bottleneck_pressure_index"],
            metrics["stations"][metrics["primary_bottleneck_station"]][
                "bottleneck_pressure_index"
            ],
        )

    def test_pooling_trap_ranks_single_worker_queue_above_higher_utilization(self):
        pooled_station = _station_metrics(75.0, 2.25, 1)
        larger_team = _station_metrics(78.0, 1.38, 9)

        self.assertGreater(
            pooled_station["bottleneck_pressure_index"],
            larger_team["bottleneck_pressure_index"],
        )
        self.assertEqual(
            select_primary_bottleneck(
                {
                    "Single-worker station": pooled_station,
                    "Nine-worker station": larger_team,
                }
            ),
            "Single-worker station",
        )

    def test_healthy_low_queues_keep_higher_utilization_in_front(self):
        higher_utilization = _station_metrics(48.0, 0.01, 2)
        lower_utilization = _station_metrics(29.7, 0.0, 9)

        self.assertGreater(
            higher_utilization["bottleneck_pressure_index"],
            lower_utilization["bottleneck_pressure_index"],
        )
        self.assertEqual(
            select_primary_bottleneck(
                {
                    "Higher utilization": higher_utilization,
                    "Lower utilization": lower_utilization,
                }
            ),
            "Higher utilization",
        )

    def test_overloaded_station_has_infinite_pressure_and_ranks_first(self):
        stable_station = _station_metrics(99.9, 100.0, 20)
        overloaded_station = _station_metrics(100.0, float("inf"), 1)

        self.assertEqual(
            calculate_bottleneck_pressure(100.0, 0.0, 1),
            float("inf"),
        )
        self.assertEqual(
            calculate_bottleneck_pressure(120.0, 1.0, 1),
            float("inf"),
        )
        self.assertTrue(
            math.isinf(overloaded_station["bottleneck_pressure_index"])
        )
        self.assertEqual(
            select_primary_bottleneck(
                {
                    "Stable station": stable_station,
                    "Overloaded station": overloaded_station,
                }
            ),
            "Overloaded station",
        )

    def test_staffing_water_fill_relieves_solo_queue_before_pooled_station(self):
        rows = _pressure_trap_rows()
        pooled_split_metrics = _calculate_metrics_for_rows(
            {
                "Receiving": 9,
                "Inspection": 1,
                "Refurbish": 1,
                "Dispatch": 1,
            },
            rows,
            1.0,
        )
        receiving = pooled_split_metrics["stations"]["Receiving"]
        inspection = pooled_split_metrics["stations"]["Inspection"]
        self.assertAlmostEqual(receiving["utilization_pct"], 80.0)
        self.assertAlmostEqual(inspection["utilization_pct"], 75.0)
        self.assertLess(receiving["bottleneck_pressure_index"], 65.0)
        self.assertGreater(inspection["bottleneck_pressure_index"], 65.0)

        allocation = optimize_staffing(
            total_workers=13,
            rows=rows,
            arrival_rate_boxes_per_hour=1.0,
        )
        self.assertEqual(allocation["Receiving"], 9)
        self.assertEqual(allocation["Inspection"], 2)
        self.assertEqual(sum(allocation.values()), 13)

    def test_pressure_staffing_adds_worker_for_queue_pressure_alone(self):
        workers = minimum_staffing_for_pressure(
            target_utilization_pct=85.0,
            target_bpi=65.0,
            rows=_pressure_trap_rows(),
            arrival_rate_boxes_per_hour=1.0,
        )

        self.assertEqual(workers["Inspection"], 2)
        self.assertEqual(workers["Receiving"], 9)
        self.assertEqual(workers["Refurbish"], 1)
        self.assertEqual(workers["Dispatch"], 1)


if __name__ == "__main__":
    unittest.main()
