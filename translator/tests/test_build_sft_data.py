"""Regression tests for robust Translator SFT data construction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from online_pipeline.prompts import (
    TRANSLATE_SYSTEM,
    build_translate_messages,
    format_translation_knowledge,
)
from translator.build_sft_data import (
    SourceRecord,
    build_examples,
    build_ratio_examples,
    cache_record,
    is_validation_record,
    load_source_records,
    source_split_key,
    validate_model_items,
)


class BuildSFTDataTests(unittest.TestCase):
    def setUp(self) -> None:
        negative = {
            "sense": "to drop cooked beans",
            "target_equivalents": ["把豆子洒出来"],
            "register": "neutral",
            "cultural_note": "A literal description of an accident.",
            "translation_guidance": "按字面译为“把豆子洒了”。",
            "error_type": "literal_figurative_confusion",
            "conflict_reason": "The context is about disclosing a secret.",
        }
        self.record = {
            "source_id": "sample-1",
            "source_index": 1,
            "source": "Don't spill the beans before Friday.",
            "original_expression": "spill the beans",
            "original_explanation": ("泄露秘密 - 俚语，指把本应保密的事情说出去。"),
            "original_translation": "周五之前别泄密。",
            "positive_knowledge": {
                "sense": "泄露秘密 - 俚语，指把本应保密的事情说出去。",
                "target_equivalents": ["泄密", "说漏嘴"],
                "register": "informal",
                "cultural_note": "A common idiom for revealing a secret.",
                "translation_guidance": "结合否定语气，译为“别泄密”。",
            },
            "hard_negative": negative,
            "builder_model": "test-model",
            "prompt_version": "test-version",
        }

    def test_variants_share_translation_only_target(self) -> None:
        examples = build_examples([self.record])

        self.assertEqual([item["metadata"]["variant"] for item in examples], ["A", "C"])
        self.assertEqual(
            {item["conversations"][2]["value"] for item in examples},
            {self.record["original_translation"]},
        )
        for item in examples:
            self.assertEqual(
                [turn["from"] for turn in item["conversations"]],
                ["system", "human", "gpt"],
            )
            self.assertEqual(item["conversations"][0]["value"], TRANSLATE_SYSTEM)
            self.assertEqual(item["conversations"][2]["from"], "gpt")
            self.assertNotIn("conflict_reason", item["conversations"][1]["value"])
            self.assertNotIn("error_type", item["conversations"][1]["value"])

        correct_prompt = examples[0]["conversations"][1]["value"]
        negative_prompt = examples[1]["conversations"][1]["value"]
        for prompt in (correct_prompt, negative_prompt):
            self.assertIn("Expression: spill the beans", prompt)
            self.assertIn("Sense:", prompt)
            self.assertIn("Target equivalents:", prompt)
            self.assertIn("Translation guidance:", prompt)
            self.assertIn("Register:", prompt)
            self.assertIn("Cultural note:", prompt)
            self.assertIn("fallible evidence", prompt)
        self.assertIn(
            "Sense: 泄露秘密 - 俚语，指把本应保密的事情说出去。",
            correct_prompt,
        )
        self.assertIn("Target equivalents: 泄密, 说漏嘴", correct_prompt)
        self.assertIn(
            "Translation guidance: 结合否定语气，译为“别泄密”。", correct_prompt
        )
        self.assertIn("Register: informal", correct_prompt)
        self.assertIn(
            "Cultural note: A common idiom for revealing a secret.", correct_prompt
        )
        self.assertIn("Target equivalents: 把豆子洒出来", negative_prompt)
        self.assertNotIn("泄露秘密", negative_prompt)

    def test_sft_messages_exactly_match_online_translator_messages(self) -> None:
        [example, _negative] = build_examples([self.record])
        expected_knowledge = format_translation_knowledge(
            expression=self.record["original_expression"],
            **self.record["positive_knowledge"],
        )
        expected = build_translate_messages(
            sentence=self.record["source"],
            source_lang="en",
            target_lang="zh",
            knowledge=expected_knowledge,
        )

        self.assertEqual(
            example["conversations"][:2],
            [
                {"from": "system", "value": expected[0]["content"]},
                {"from": "human", "value": expected[1]["content"]},
            ],
        )

    def test_loader_filters_no_slang_and_keeps_inflected_idiom(self) -> None:
        instruction = (
            "If it does not mention any slang term, please just translate the "
            "sentence into Chinese.\n"
        )
        rows = [
            {
                "conversations": [
                    {"from": "human", "value": instruction + "He spills the beans."},
                    {
                        "from": "gpt",
                        "value": (
                            "Slang Term: spill the beans\n\n"
                            "Explanation: 泄密。\n\nTranslation: 他泄密了。"
                        ),
                    },
                ]
            },
            {
                "conversations": [
                    {"from": "human", "value": instruction + "He cooked the beans."},
                    {
                        "from": "gpt",
                        "value": "No slang\n\nExplanation: 煮豆子。\n\nTranslation: 他煮了豆子。",
                    },
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.jsonl"
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            records = load_source_records(path)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].index, 0)
        self.assertEqual(records[0].original_expression, "spill the beans")
        self.assertEqual(records[0].original_explanation, "泄密。")
        self.assertEqual(records[0].original_translation, "他泄密了。")

    def test_builder_adds_a_fields_without_rewriting_original_sense(self) -> None:
        source = SourceRecord(
            index=7,
            source_id="sample-7",
            fingerprint="fingerprint-7",
            source="Don't spill the beans.",
            original_expression="spill the beans",
            original_explanation="泄露秘密。",
            original_translation="别泄密。",
        )
        model_payload = {
            "items": [
                {
                    "index": 7,
                    # Extra model fields must never replace original A data.
                    "translation": "错误译文",
                    "detected_expression": "wrong expression",
                    "positive_knowledge": {
                        # This extra generated sense must never replace the original.
                        "sense": "model-generated wrong replacement",
                        "target_equivalents": ["泄密", "说漏嘴"],
                        "register": "informal",
                        "cultural_note": "Used when a secret is revealed.",
                        "translation_guidance": "自然译为“泄密”。",
                    },
                    "hard_negative": self.record["hard_negative"],
                }
            ]
        }

        [result] = validate_model_items(
            json.dumps(model_payload, ensure_ascii=False), [source]
        )
        cached = cache_record(source, result, "test-model")

        self.assertEqual(set(result), {"positive_knowledge", "hard_negative"})
        self.assertEqual(
            result["positive_knowledge"]["target_equivalents"], ["泄密", "说漏嘴"]
        )
        self.assertEqual(result["positive_knowledge"]["sense"], "泄露秘密。")
        self.assertEqual(
            result["positive_knowledge"]["translation_guidance"],
            "自然译为“泄密”。",
        )
        self.assertEqual(cached["detected_expression"], "spill the beans")
        self.assertEqual(cached["translation"], "别泄密。")
        self.assertEqual(cached["original_explanation"], "泄露秘密。")

    def test_positive_and_negative_target_equivalents_cannot_overlap(self) -> None:
        source = SourceRecord(
            index=7,
            source_id="sample-7",
            fingerprint="fingerprint-7",
            source="Don't spill the beans.",
            original_expression="spill the beans",
            original_explanation="泄露秘密。",
            original_translation="别泄密。",
        )
        model_payload = {
            "items": [
                {
                    "index": 7,
                    "positive_knowledge": {
                        "target_equivalents": ["把豆子洒出来"],
                        "register": "informal",
                        "cultural_note": "Used when a secret is revealed.",
                        "translation_guidance": "自然译为“泄密”。",
                    },
                    "hard_negative": self.record["hard_negative"],
                }
            ]
        }

        with self.assertRaisesRegex(ValueError, "target equivalents overlap"):
            validate_model_items(
                json.dumps(model_payload, ensure_ascii=False), [source]
            )

    def test_each_source_emits_exactly_one_a_and_one_c(self) -> None:
        examples = build_examples([self.record, self.record])
        self.assertEqual(len(examples), 4)
        self.assertEqual(
            [item["metadata"]["variant"] for item in examples],
            ["A", "C", "A", "C"],
        )

    def test_final_export_has_exact_two_to_one_a_c_ratio(self) -> None:
        records = []
        for index in range(5):
            record = dict(self.record)
            record["source_id"] = f"sample-{index}"
            record["source_index"] = index
            record["source_fingerprint"] = f"fingerprint-{index}"
            records.append(record)

        examples, dropped = build_ratio_examples(records, seed=42)
        variants = [item["metadata"]["variant"] for item in examples]

        self.assertEqual(variants.count("A"), 4)
        self.assertEqual(variants.count("C"), 2)
        self.assertEqual(dropped, 1)

    def test_ratio_export_is_deterministic(self) -> None:
        records = []
        for index in range(4):
            record = dict(self.record)
            record["source_id"] = f"sample-{index}"
            record["source_index"] = index
            record["source_fingerprint"] = f"fingerprint-{index}"
            records.append(record)

        first, _ = build_ratio_examples(records, seed=7)
        second, _ = build_ratio_examples(reversed(records), seed=7)
        first_ids = [item["metadata"]["source_id"] for item in first]
        second_ids = [item["metadata"]["source_id"] for item in second]

        self.assertEqual(first_ids, second_ids)

    def test_training_uses_online_compatible_qwen3_no_thinking_template(self) -> None:
        config_path = (
            Path(__file__).resolve().parents[1] / "train/qwen3_8b_lora_sft.yaml"
        )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        self.assertEqual(config["template"], "qwen3")
        self.assertIs(config["enable_thinking"], False)

    def test_duplicate_source_text_has_one_split_assignment(self) -> None:
        source_a = "  Don't   spill the beans before Friday. "
        source_b = "don't spill the beans before friday."

        self.assertEqual(source_split_key(source_a), source_split_key(source_b))
        self.assertEqual(
            is_validation_record(source_a, 0.02, 42),
            is_validation_record(source_b, 0.02, 42),
        )


if __name__ == "__main__":
    unittest.main()
