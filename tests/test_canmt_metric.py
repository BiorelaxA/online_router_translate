import unittest
from unittest.mock import patch

from eval.metric.CanMT.canmt_all import (
    PROMPT_VERSION,
    build_messages,
    build_summary,
    call_judge,
    parse_evaluation,
    store_evaluation,
)


class CanMTMetricTests(unittest.TestCase):
    def setUp(self):
        self.entry = {
            "sentence": "We're cooked.",
            "direct_deepseek_v4_pro": "我们完蛋了。",
            "idiom": "cooked",
            "final_translation": "我们完蛋了。",
            "direct_8B": "我们被煮熟了。",
        }

    def test_csi_dimensions_include_csi_and_candidate(self):
        messages = build_messages(
            self.entry,
            "final_translation",
            "contextual_accuracy",
            source_field="sentence",
            reference_field="direct_deepseek_v4_pro",
            csi_field="idiom",
            source_lang="en",
            target_lang="zh",
        )
        prompt = messages[1]["content"]
        self.assertIn("* CSIs: cooked", prompt)
        self.assertIn("* Translation: 我们完蛋了。", prompt)
        self.assertIn('"Contextual_Accuracy"', prompt)

    def test_non_csi_dimensions_do_not_include_csi(self):
        messages = build_messages(
            self.entry,
            "direct_8B",
            "fidelity",
            source_field="sentence",
            reference_field="direct_deepseek_v4_pro",
            csi_field="idiom",
            source_lang="en",
            target_lang="zh",
        )
        self.assertNotIn("* CSIs:", messages[1]["content"])

    def test_parse_nested_json_and_validate_range(self):
        result = parse_evaluation(
            'prefix {"Naturalness":{"score":"6","reason":"Fluent."}} suffix',
            "naturalness",
        )
        self.assertEqual(result, {"score": 6, "reason": "Fluent."})
        with self.assertRaisesRegex(ValueError, "Invalid Naturalness score"):
            parse_evaluation(
                '{"Naturalness":{"score":8,"reason":"Too high."}}',
                "naturalness",
            )

    def test_summary_tracks_partial_results(self):
        store_evaluation(
            self.entry,
            "final_translation",
            "naturalness",
            {"score": 7, "reason": "Natural."},
            "judge-model",
        )
        summary = build_summary(
            [self.entry],
            model="judge-model",
            candidates=["final_translation"],
            dimensions=["naturalness", "fidelity"],
            source_field="sentence",
            reference_field="direct_deepseek_v4_pro",
            csi_field="idiom",
            source_lang="en",
            target_lang="zh",
        )
        candidate = summary["candidates"]["final_translation"]
        self.assertEqual(candidate["dimensions"]["Naturalness"]["score_mean"], 7)
        self.assertEqual(candidate["dimensions"]["Fidelity"]["pending"], 1)
        saved = self.entry["canmt_evaluation"]["final_translation"]["Naturalness"]
        self.assertEqual(saved["prompt_version"], PROMPT_VERSION)

    def test_each_api_attempt_is_logged_with_task_metadata(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return (
                    b'{"choices":[{"message":{"content":'
                    b'"{\\"Naturalness\\":{\\"score\\":6,'
                    b'\\"reason\\":\\"Fluent.\\"}}"}}],'
                    b'"usage":{"prompt_tokens":10,"completion_tokens":5,'
                    b'"total_tokens":15}}'
                )

        with patch(
            "eval.metric.CanMT.canmt_all.urllib.request.urlopen",
            return_value=FakeResponse(),
        ), patch("eval.metric.CanMT.canmt_all.log_call") as mocked_log:
            result = call_judge(
                base_url="https://example.invalid/v1",
                api_key="secret-not-logged",
                model="judge-model",
                entry=self.entry,
                record_index=3,
                candidate_field="final_translation",
                dimension_name="naturalness",
                input_path=__file__,
                source_field="sentence",
                reference_field="direct_deepseek_v4_pro",
                csi_field="idiom",
                source_lang="en",
                target_lang="zh",
                max_tokens=512,
                timeout=10,
                use_response_format=True,
                attempt=2,
            )

        self.assertEqual(result["score"], 6)
        mocked_log.assert_called_once()
        logged = mocked_log.call_args.kwargs
        self.assertTrue(logged["success"])
        self.assertEqual(logged["metadata"]["record_index"], 3)
        self.assertEqual(logged["metadata"]["candidate_field"], "final_translation")
        self.assertEqual(logged["metadata"]["dimension"], "naturalness")
        self.assertEqual(logged["metadata"]["attempt"], 2)
        self.assertNotIn("secret-not-logged", str(logged))


if __name__ == "__main__":
    unittest.main()
