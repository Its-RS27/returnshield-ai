import math
import unittest

from ie_engine import (
    DEFAULT_WORKERS,
    STATIONS,
    calculate_bottleneck_pressure,
    calculate_station_metrics,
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


if __name__ == "__main__":
    unittest.main()
