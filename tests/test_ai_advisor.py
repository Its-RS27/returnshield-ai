import unittest
from unittest.mock import patch

from ai_advisor import estimate_custom_scenario


class EstimateCustomScenarioTests(unittest.TestCase):
    @patch("ai_advisor._generate_json")
    def test_clamps_multiplier_and_grounds_prompt(self, generate_json):
        generate_json.return_value = {
            "volume_multiplier": 12.7,
            "is_festive": True,
            "rationale": "A sale and weather disruption can raise returns.",
        }

        result = estimate_custom_scenario(
            description="Monsoon delays during a weekend sale",
            baseline_arrival_rate=4.25,
            min_mult=1.0,
            max_mult=10.0,
        )

        self.assertEqual(
            result,
            {
                "volume_multiplier": 10.0,
                "is_festive": True,
                "rationale": "A sale and weather disruption can raise returns.",
            },
        )
        prompt = generate_json.call_args.args[0]
        self.assertIn("4.2500 boxes/hour", prompt)
        self.assertIn("Normal Day = 1.0x", prompt)
        self.assertIn("Staff Shortage = 2.5x", prompt)
        self.assertIn("COD Fashion Wave = 3.8x", prompt)
        self.assertIn("Diwali Mega Sale = 5.5x", prompt)

    @patch("ai_advisor._generate_json")
    def test_rounds_valid_multiplier_to_one_decimal(self, generate_json):
        generate_json.return_value = {
            "volume_multiplier": 3.26,
            "is_festive": False,
            "rationale": "The described event suggests a moderate increase.",
        }

        result = estimate_custom_scenario(
            description="A weekend promotion",
            baseline_arrival_rate=4.0,
            min_mult=1.0,
            max_mult=10.0,
        )

        self.assertEqual(result["volume_multiplier"], 3.3)
        self.assertFalse(result["is_festive"])


if __name__ == "__main__":
    unittest.main()
