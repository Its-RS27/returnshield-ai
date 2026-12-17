from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from google.genai.errors import ServerError

from ai_advisor import MODEL_FALLBACK_CHAIN, estimate_custom_scenario


class EstimateCustomScenarioTests(unittest.TestCase):
    @patch("ai_advisor._create_gemini_client")
    @patch("ai_advisor._generate_json_with_fallback")
    def test_clamps_multiplier_and_grounds_prompt(
        self, generate_json, create_client
    ):
        client = object()
        create_client.return_value = client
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
        self.assertIs(generate_json.call_args.args[0], client)
        prompt = generate_json.call_args.args[1]
        self.assertIn("4.2500 boxes/hour", prompt)
        self.assertIn("Normal Day = 1.0x", prompt)
        self.assertIn("Staff Shortage = 2.5x", prompt)
        self.assertIn("COD Fashion Wave = 3.8x", prompt)
        self.assertIn("Diwali Mega Sale = 5.5x", prompt)
        self.assertEqual(
            generate_json.call_args.args[2],
            {"response_mime_type": "application/json"},
        )

    @patch("ai_advisor._create_gemini_client")
    @patch("ai_advisor._generate_json_with_fallback")
    def test_rounds_valid_multiplier_to_one_decimal(
        self, generate_json, create_client
    ):
        create_client.return_value = object()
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

    @patch("ai_advisor.time.sleep")
    @patch("ai_advisor._create_gemini_client")
    def test_retries_503_then_falls_back_to_second_model(
        self, create_client, sleep
    ):
        client = Mock()
        unavailable_error = {
            "status": "UNAVAILABLE",
            "message": "Temporary capacity issue.",
        }
        client.models.generate_content.side_effect = [
            ServerError(503, unavailable_error),
            ServerError(503, unavailable_error),
            SimpleNamespace(
                text=(
                    '{"volume_multiplier": 3.4, "is_festive": false, '
                    '"rationale": "A brief promotion adds moderate volume."}'
                )
            ),
        ]
        create_client.return_value = client

        result = estimate_custom_scenario(
            description="A brief weekend promotion",
            baseline_arrival_rate=4.0,
            min_mult=1.0,
            max_mult=10.0,
        )

        self.assertEqual(result["volume_multiplier"], 3.4)
        self.assertEqual(
            [
                call_args.kwargs["model"]
                for call_args in client.models.generate_content.call_args_list
            ],
            [
                MODEL_FALLBACK_CHAIN[0],
                MODEL_FALLBACK_CHAIN[0],
                MODEL_FALLBACK_CHAIN[1],
            ],
        )
        self.assertEqual(sleep.call_args_list, [call(0.8)])
        for call_args in client.models.generate_content.call_args_list:
            config = call_args.kwargs["config"]
            self.assertEqual(
                config,
                {"response_mime_type": "application/json"},
            )
            self.assertFalse(
                {"temperature", "top_p", "top_k"}.intersection(config)
            )

    @patch("ai_advisor.time.sleep")
    @patch("ai_advisor._create_gemini_client")
    def test_exhausted_chain_raises_concise_status(
        self, create_client, _sleep
    ):
        client = Mock()
        client.models.generate_content.side_effect = [
            ServerError(
                503,
                {
                    "status": "UNAVAILABLE",
                    "message": "Temporary capacity issue.",
                },
            )
            for _ in range(len(MODEL_FALLBACK_CHAIN) * 2)
        ]
        create_client.return_value = client

        with self.assertRaises(RuntimeError) as raised:
            estimate_custom_scenario(
                description="A brief weekend promotion",
                baseline_arrival_rate=4.0,
                min_mult=1.0,
                max_mult=10.0,
            )

        self.assertEqual(
            client.models.generate_content.call_count,
            len(MODEL_FALLBACK_CHAIN) * 2,
        )
        self.assertEqual(
            str(raised.exception),
            "All Gemini models are temporarily busy (503). "
            "Please try again in a few seconds.",
        )
        self.assertNotIn("Temporary capacity issue.", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
