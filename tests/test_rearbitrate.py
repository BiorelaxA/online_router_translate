import unittest

from online_pipeline.rearbitrate import rearbitrate_entry
from online_pipeline.services import Arbitrator


class RecordingModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.messages = []

    def complete(self, messages, *, temperature=0.0):
        self.messages.append(messages)
        return next(self.outputs)


class RearbitrateTests(unittest.TestCase):
    def test_replaces_saved_c0_with_direct_8b_for_arbitration(self):
        model = RecordingModel(
            ['{"selected_candidate_id":"candidate_1","reason":"most faithful"}']
        )
        entry = {
            "sentence": "We're cooked.",
            "detect_idiom": ["cooked"],
            "reference": "REFERENCE_MUST_NOT_LEAK",
            "direct_deepseek_v4_pro": "MODEL_REFERENCE_MUST_NOT_LEAK",
            "direct_8B": "我们直接完蛋了。",
            "translation_candidates": [
                {"candidate_id": "c0", "translation": "我们被煮熟了。"},
                {
                    "candidate_id": "c1",
                    "translation": "我们完蛋了。",
                    "knowledge_id": "secret-provenance",
                    "sense": "doomed or in serious trouble",
                    "target_equivalents": ["完蛋了"],
                    "translation_guidance": "按语境表达陷入困境，不保留烹饪意象。",
                    "register": "informal",
                    "cultural_note": "A contemporary slang use.",
                },
            ],
            "arbitration": {"selected_candidate_id": "c1"},
            "final_translation": "旧结果",
            "cot_result": "旧结果",
            "online_pipeline_trace": {
                "detection": {
                    "reasoning": "The expression likely signals impending failure."
                }
            },
        }

        result = rearbitrate_entry(entry, Arbitrator(model), "en", "zh")

        self.assertEqual(result["arbitration"]["selected_candidate_id"], "direct_8B")
        self.assertEqual(result["final_translation"], "我们直接完蛋了。")
        self.assertEqual(result["cot_result"], "我们直接完蛋了。")
        prompt = "\n".join(message["content"] for message in model.messages[0])
        self.assertIn('"candidate_id": "candidate_1"', prompt)
        self.assertIn('"candidate_id": "candidate_2"', prompt)
        self.assertNotIn('"candidate_id": "c0"', prompt)
        self.assertNotIn("我们被煮熟了。", prompt)
        self.assertNotIn("REFERENCE_MUST_NOT_LEAK", prompt)
        self.assertNotIn("MODEL_REFERENCE_MUST_NOT_LEAK", prompt)
        self.assertNotIn("secret-provenance", prompt)
        self.assertIn('"retrieved_sense": "doomed or in serious trouble"', prompt)
        self.assertIn("按语境表达陷入困境，不保留烹饪意象。", prompt)
        self.assertIn('"register": "informal"', prompt)
        self.assertIn("A contemporary slang use.", prompt)
        self.assertIn("The expression likely signals impending failure.", prompt)
        self.assertIn('"knowledge": null', prompt)

    def test_falls_back_to_legacy_detector_reasoning(self):
        model = RecordingModel(
            ['{"selected_candidate_id":"candidate_2","reason":"sense fits"}']
        )
        entry = {
            "sentence": "We're cooked.",
            "detect_idiom": ["cooked"],
            "dpo_eval_8B": "LEGACY_DETECTOR_REASONING",
            "direct_8B": "我们被煮熟了。",
            "translation_candidates": [
                {"candidate_id": "c0", "translation": "我们被煮熟了。"},
                {
                    "candidate_id": "c1",
                    "translation": "我们完蛋了。",
                    "sense": "doomed",
                    "translation_guidance": "译为完蛋了。",
                },
            ],
        }

        rearbitrate_entry(entry, Arbitrator(model), "en", "zh")

        prompt = "\n".join(message["content"] for message in model.messages[0])
        self.assertIn("LEGACY_DETECTOR_REASONING", prompt)

    def test_single_direct_8b_skips_model_and_updates_evaluation_fields(self):
        model = RecordingModel([])
        entry = {
            "sentence": "Plain sentence.",
            "direct_8B": "这是 direct_8B 译文。",
            "translation_candidates": [
                {"candidate_id": "c0", "translation": "普通句子。"}
            ],
            "final_translation": "旧结果",
            "cot_result": "旧结果",
        }

        result = rearbitrate_entry(entry, Arbitrator(model), "en", "zh")

        self.assertEqual(result["arbitration"]["selected_candidate_id"], "direct_8B")
        self.assertEqual(result["final_translation"], "这是 direct_8B 译文。")
        self.assertEqual(model.messages, [])

    def test_rejects_saved_results_without_c0(self):
        model = RecordingModel([])
        entry = {
            "sentence": "We're cooked.",
            "direct_8B": "我们完蛋了。",
            "translation_candidates": [
                {"candidate_id": "c1", "translation": "我们完蛋了。"}
            ],
        }

        with self.assertRaisesRegex(ValueError, "does not contain c0"):
            rearbitrate_entry(entry, Arbitrator(model), "en", "zh")

    def test_rejects_saved_results_without_direct_8b(self):
        model = RecordingModel([])
        entry = {
            "sentence": "We're cooked.",
            "translation_candidates": [
                {"candidate_id": "c0", "translation": "我们被煮熟了。"}
            ],
        }

        with self.assertRaisesRegex(ValueError, "direct_8B"):
            rearbitrate_entry(entry, Arbitrator(model), "en", "zh")


if __name__ == "__main__":
    unittest.main()
