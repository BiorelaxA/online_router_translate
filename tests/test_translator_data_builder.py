import json
import unittest
from unittest import mock

from translator import build_sft_data as builder


def source_record(index: int, source: str) -> builder.SourceRecord:
    fingerprint = builder.record_fingerprint(
        index, source, "hooked", "控制", "原始译文"
    )
    return builder.SourceRecord(
        index=index,
        source_id=f"test-{index}-{fingerprint[:8]}",
        fingerprint=fingerprint,
        source=source,
        original_expression="hooked",
        original_explanation="控制",
        original_translation="原始译文",
    )


def positive_item(index: int = 0) -> dict:
    return {
        "index": index,
        "translation": "他已经完全控制住她了。",
        "detected_expression": "got his hooks in her",
        "correct_knowledge": {
            "sense": "to gain strong control or influence over someone",
            "target_equivalents": ["控制住她", "牢牢影响她"],
            "register": "informal, usually negative",
            "cultural_note": "The hook metaphor suggests entrapment.",
            "translation_guidance": "按语境译为控制或牢牢影响，不直译钩子。",
        },
        "hard_negative": {
            "sense": "short catchy musical phrases in a song",
            "target_equivalents": ["歌曲中抓耳的旋律"],
            "register": "informal music terminology",
            "cultural_note": "A hook is the memorable part of a song.",
            "translation_guidance": "将其译为歌曲中抓耳的副歌或旋律。",
            "error_type": "wrong_sense",
            "conflict_reason": "The sentence describes interpersonal control, not music.",
        },
    }


class FakeHTTPResponse:
    def __init__(self, payload: dict):
        self.data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.data


class BuilderTests(unittest.TestCase):
    def test_parse_legacy_record(self):
        prompt = (
            "Old instruction. " + builder.SOURCE_INSTRUCTION_END + "\n"
            "Why? Because Reddington's got his hooks in her?"
        )
        answer = (
            "Slang Term: got his hooks in her\n\n"
            "Explanation: 对她有很强的控制力。\n\n"
            "Translation: 为什么？因为雷丁顿控制住她了？"
        )
        self.assertEqual(
            builder.extract_source(prompt),
            "Why? Because Reddington's got his hooks in her?",
        )
        self.assertEqual(
            builder.extract_legacy_answer(answer),
            (
                "got his hooks in her",
                "对她有很强的控制力。",
                "为什么？因为雷丁顿控制住她了？",
            ),
        )

    def test_validate_and_expand_positive_item(self):
        record = source_record(0, "He got his hooks in her already.")
        content = json.dumps({"items": [positive_item()]}, ensure_ascii=False)
        result = builder.validate_model_items(content, [record])[0]
        cached = builder.cache_record(record, result, "test-model")
        examples = builder.build_examples([cached])

        self.assertEqual([x["metadata"]["variant"] for x in examples], ["A", "C"])
        targets = {x["conversations"][1]["value"] for x in examples}
        self.assertEqual(targets, {"他已经完全控制住她了。"})
        for example in examples:
            prompt = example["conversations"][0]["value"]
            self.assertIn("Detected expression:\ngot his hooks in her", prompt)
            self.assertNotIn("External knowledge:\nNone", prompt)
        self.assertIn("a song", examples[1]["conversations"][0]["value"])
        self.assertNotIn("conflict_reason", examples[1]["conversations"][0]["value"])
        self.assertNotIn("wrong_sense", examples[1]["conversations"][0]["value"])

    def test_rejects_missing_context_matching_knowledge(self):
        record = source_record(3, "The forest is full of dead trees.")
        item = positive_item(3)
        item.update(
            {
                "translation": "森林里到处都是枯树。",
                "detected_expression": None,
                "correct_knowledge": None,
            }
        )
        with self.assertRaisesRegex(ValueError, "detected_expression"):
            builder.validate_model_items(
                json.dumps({"items": [item]}, ensure_ascii=False), [record]
            )

    def test_rejects_non_source_expression_span(self):
        record = source_record(0, "He got his hooks in her already.")
        item = positive_item()
        item["detected_expression"] = "can of worms"
        with self.assertRaisesRegex(ValueError, "not an exact source substring"):
            builder.validate_model_items(
                json.dumps({"items": [item]}, ensure_ascii=False), [record]
            )

    def test_split_keeps_variants_together(self):
        source_id = "stable-source-id"
        first = builder.is_validation_record(source_id, 0.2, 42)
        for _variant in builder.VARIANTS:
            self.assertEqual(builder.is_validation_record(source_id, 0.2, 42), first)

    @mock.patch.object(builder, "log_call")
    @mock.patch.object(builder.urllib.request, "urlopen")
    def test_successful_api_attempt_is_logged(self, urlopen, log_call):
        record = source_record(0, "He got his hooks in her already.")
        response_content = json.dumps({"items": [positive_item()]}, ensure_ascii=False)
        urlopen.return_value = FakeHTTPResponse(
            {"choices": [{"message": {"content": response_content}}], "usage": {}}
        )

        result = builder.call_builder(
            base_url="https://example.invalid/v1",
            api_key="secret-not-logged",
            model="test-model",
            records=[record],
            input_path=builder.DEFAULT_INPUT,
            max_tokens=None,
            timeout=10,
            use_response_format=True,
            attempt=1,
        )

        self.assertEqual(len(result), 1)
        log_call.assert_called_once()
        kwargs = log_call.call_args.kwargs
        self.assertTrue(kwargs["success"])
        self.assertIsNone(kwargs["error"])
        self.assertNotIn("secret-not-logged", json.dumps(kwargs, ensure_ascii=False))

    @mock.patch.object(builder, "log_call")
    @mock.patch.object(builder.urllib.request, "urlopen")
    def test_parse_failure_api_attempt_is_logged(self, urlopen, log_call):
        record = source_record(0, "He got his hooks in her already.")
        urlopen.return_value = FakeHTTPResponse(
            {"choices": [{"message": {"content": "not json"}}]}
        )

        with self.assertRaises(ValueError):
            builder.call_builder(
                base_url="https://example.invalid/v1",
                api_key="secret-not-logged",
                model="test-model",
                records=[record],
                input_path=builder.DEFAULT_INPUT,
                max_tokens=None,
                timeout=10,
                use_response_format=True,
                attempt=1,
            )

        log_call.assert_called_once()
        kwargs = log_call.call_args.kwargs
        self.assertFalse(kwargs["success"])
        self.assertIn("ValueError", kwargs["error"])
        self.assertEqual(
            kwargs["response_data"]["choices"][0]["message"]["content"],
            "not json",
        )


if __name__ == "__main__":
    unittest.main()
