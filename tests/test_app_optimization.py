from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


APP_FILE = Path(__file__).resolve().parents[1] / "app.py"


class StaffingAppTests(unittest.TestCase):
    def test_auto_optimize_runs_for_normal_and_diwali_presets(self):
        for preset in ("Normal Day (1.0x)", "Diwali Mega Sale (5.5x)"):
            with self.subTest(preset=preset):
                app = AppTest.from_file(str(APP_FILE), default_timeout=60).run()
                self.assertFalse(app.exception, [str(err.value) for err in app.exception])
                if preset != "Normal Day (1.0x)":
                    app.selectbox(key="scenario_preset").set_value(preset).run()
                    self.assertFalse(
                        app.exception, [str(err.value) for err in app.exception]
                    )

                app.button(key="auto_optimize_staffing").click().run()

                self.assertFalse(
                    app.exception, [str(err.value) for err in app.exception]
                )
                comparison = app.session_state["optimization_comparison"]
                self.assertIn("before_bpi", comparison)
                self.assertIn("after_bpi", comparison)

    @patch(
        "ie_engine.minimum_staffing_for_pressure",
        return_value={
            "Receiving": 2,
            "Inspection": 2,
            "Refurbish": 1,
            "Dispatch": 1,
        },
    )
    def test_surge_request_and_approval_preserve_bpi(self, _minimum_staffing):
        app = AppTest.from_file(str(APP_FILE), default_timeout=60).run()
        app.selectbox(key="scenario_preset").set_value(
            "Diwali Mega Sale (5.5x)"
        ).run()
        for station in ("Receiving", "Inspection", "Refurbish", "Dispatch"):
            app.slider(key=f"workers_{station.lower()}").set_value(1)
        app.run()
        app.button(key="auto_optimize_staffing").click().run()

        self.assertFalse(app.exception, [str(err.value) for err in app.exception])
        _minimum_staffing.assert_called_once()
        self.assertEqual(
            _minimum_staffing.call_args.kwargs["target_bpi"], 65.0
        )
        request = app.session_state["surge_request"]
        self.assertIn("after_bpi", request)
        requested_bpi = request["after_bpi"]

        app.button(key="approve_surge_hiring").click().run()

        self.assertFalse(app.exception, [str(err.value) for err in app.exception])
        self.assertEqual(
            app.session_state["optimization_comparison"]["after_bpi"],
            requested_bpi,
        )


if __name__ == "__main__":
    unittest.main()
