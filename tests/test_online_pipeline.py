import json
import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from online_pipeline.cli import (
    _process_entries,
    parse_translation_adapters,
    resolve_tavily_api_keys,
)
from online_pipeline.memory import Mem0KnowledgeMemory
from online_pipeline.pipeline import OnlineTranslationPipeline, PipelineConfig
from online_pipeline.schemas import Evidence, TranslationCandidate, TranslationKnowledge
from online_pipeline.services import (
    Arbitrator,
    Detector,
    KnowledgeSynthesizer,
    TavilyKeysExhaustedError,
    TavilySearch,
    Translator,
)


def knowledge(identifier="tk_en_cooked_001"):
    return TranslationKnowledge(
        knowledge_id=identifier,
        expression="cooked",
        aliases=[],
        sense="doomed or in serious trouble",
        type="slang",
        source_lang="en",
        definition_lang="en",
        target_lang="zh",
        target_equivalents=["完蛋了", "陷入严重困境"],
        translation_guidance="按语境译为处境糟糕，不要保留烹饪意象。",
        register="informal",
        cultural_note="",
        example="We're cooked.",
        confidence=0.91,
        last_verified=date.today().isoformat(),
        evidence=[Evidence("https://example.com/cooked", "Source")],
    )


class FakeModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def complete(self, messages, *, temperature=0.0):
        return next(self.outputs)


class FakeMemory:
    def __init__(self, results, *, search_error=None, add_error=None):
        self.results = results
        self.search_error = search_error
        self.add_error = add_error
        self.queries = []
        self.added = []

    def search(self, expression, source_lang, target_lang, top_k):
        self.queries.append(expression)
        if self.search_error:
            raise self.search_error
        return list(self.results)

    def add(self, item):
        if self.add_error:
            raise self.add_error
        self.added.append(item)


class FakeWeb:
    def __init__(self, *, error=None):
        self.calls = 0
        self.error = error
        self.args = []

    def search(self, *args):
        self.calls += 1
        self.args.append(args)
        if self.error:
            raise self.error
        return [{"url": "https://example.com/cooked", "title": "Source", "content": "Meaning"}]


class PipelineTests(unittest.TestCase):
    def test_adapter_mode_routes_only_knowledge_translation_to_matching_adapter(self):
        base_model = FakeModel(["base c0 译文"])
        adapter_model = FakeModel(["我们彻底完蛋了。"])
        arbitration_model = FakeModel([
            '{"selected_candidate_id":"candidate_2","reason":"sense fits"}'
        ])
        translator = Translator(
            base_model,
            adapter_models={("en", "zh"): adapter_model},
        )
        pipeline = OnlineTranslationPipeline(
            Detector(base_model),
            FakeMemory([knowledge()]),
            FakeWeb(),
            KnowledgeSynthesizer(base_model),
            translator,
            Arbitrator(arbitration_model),
            PipelineConfig(use_translation_adapters=True),
        )

        result = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "base direct_8B 译文",
            }
        )

        self.assertEqual(result["translation_candidates"][0]["translation"], "base c0 译文")
        self.assertEqual(result["translation_candidates"][1]["translation"], "我们彻底完蛋了。")
        self.assertEqual(result["final_translation"], "我们彻底完蛋了。")
        self.assertEqual(
            result["online_pipeline_trace"]["translation_routing"],
            {
                "mode": "adapter",
                "source_lang": "en",
                "target_lang": "zh",
                "adapter_available": True,
                "adapter_used": True,
            },
        )

    def test_adapter_mode_without_detected_expression_does_not_call_adapter(self):
        base_model = FakeModel(["base c0 译文"])
        adapter_model = FakeModel([])
        pipeline = OnlineTranslationPipeline(
            Detector(base_model),
            FakeMemory([]),
            FakeWeb(),
            KnowledgeSynthesizer(base_model),
            Translator(base_model, adapter_models={("en", "zh"): adapter_model}),
            Arbitrator(base_model),
            PipelineConfig(use_translation_adapters=True),
        )

        result = pipeline.process(
            {
                "sentence": "This is ordinary.",
                "detect_idiom": [],
                "direct_8B": "base direct_8B 译文",
            }
        )

        self.assertEqual(result["final_translation"], "base direct_8B 译文")
        self.assertEqual(len(result["translation_candidates"]), 1)
        self.assertFalse(
            result["online_pipeline_trace"]["translation_routing"]["adapter_used"]
        )

    def test_mem0_custom_providers_bypass_mem0_2_allowlists(self):
        with (
            TemporaryDirectory() as qdrant_path,
            patch("mem0.Memory") as memory_class,
            patch.object(Mem0KnowledgeMemory, "_embedding_dimensions", return_value=4096),
        ):
            adapter = Mem0KnowledgeMemory(
                "trained-embedding", "translation_knowledge", qdrant_path
            )

        config = memory_class.call_args.args[0]
        self.assertIs(adapter._memory, memory_class.return_value)
        self.assertEqual(config.embedder.provider, "derea")
        self.assertEqual(config.embedder.config["model"], "trained-embedding")
        self.assertEqual(config.llm.provider, "derea_noop")
        self.assertEqual(config.vector_store.provider, "qdrant")
        self.assertEqual(config.vector_store.config.embedding_model_dims, 4096)
        memory_class.from_config.assert_not_called()

    def test_memory_hit_skips_web_and_uses_only_detected_expression_as_query(self):
        class RecordingModel(FakeModel):
            def __init__(self, outputs):
                super().__init__(outputs)
                self.messages = []

            def complete(self, messages, *, temperature=0.0):
                self.messages.append(messages)
                return super().complete(messages, temperature=temperature)

        model = RecordingModel([
            "直接翻译",
            "我们完蛋了",
            '{"selected_candidate_id":"candidate_2","reason":"sense fits",'
            '"final_translation":"ignored"}',
        ])
        memory = FakeMemory([knowledge()])
        web = FakeWeb()
        pipeline = OnlineTranslationPipeline(
            Detector(model), memory, web, KnowledgeSynthesizer(model), Translator(model), Arbitrator(model)
        )
        result = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 直接译文",
                "direct_deepseek_v4_pro": "REFERENCE_LEAK_SENTINEL",
                "reference": "EVALUATION_REFERENCE_LEAK_SENTINEL",
            }
        )
        self.assertEqual(memory.queries, ["cooked"])
        self.assertEqual(web.calls, 0)
        self.assertEqual(result["final_translation"], "我们完蛋了")
        self.assertEqual(result["cot_result"], result["final_translation"])
        arbitration_prompt = "\n".join(
            message["content"] for message in model.messages[-1]
        )
        self.assertIn('"candidate_id": "candidate_1"', arbitration_prompt)
        self.assertIn('"candidate_id": "candidate_2"', arbitration_prompt)
        self.assertNotIn('"candidate_id": "c0"', arbitration_prompt)
        self.assertNotIn('"candidate_id": "c1"', arbitration_prompt)
        self.assertNotIn("REFERENCE_LEAK_SENTINEL", arbitration_prompt)
        self.assertNotIn("EVALUATION_REFERENCE_LEAK_SENTINEL", arbitration_prompt)
        self.assertNotIn("direct translation", arbitration_prompt.lower())
        self.assertIn('"retrieved_sense": "doomed or in serious trouble"', arbitration_prompt)
        self.assertIn("按语境译为处境糟糕，不要保留烹饪意象。", arbitration_prompt)
        self.assertIn('"register": "informal"', arbitration_prompt)

    def test_no_expression_returns_direct_translation_without_memory_or_web(self):
        model = FakeModel(["这是普通句子。"])
        memory = FakeMemory([])
        web = FakeWeb()
        pipeline = OnlineTranslationPipeline(
            Detector(model), memory, web, KnowledgeSynthesizer(model), Translator(model), Arbitrator(model)
        )
        result = pipeline.process(
            {
                "sentence": "This is ordinary.",
                "detect_idiom": [],
                "direct_8B": "这是 direct_8B 普通句子。",
            }
        )
        self.assertEqual(result["final_translation"], "这是 direct_8B 普通句子。")
        self.assertEqual(memory.queries, [])
        self.assertEqual(web.calls, 0)

    def test_pipeline_arbitration_can_choose_direct_8b_over_knowledge_candidate(self):
        model = FakeModel(
            [
                "这条直接译文最忠实。",
                "这条知识译文改变了原意。",
                '{"selected_candidate_id":"candidate_1","reason":"more faithful",'
                '"final_translation":"model must not rewrite this"}',
            ]
        )
        pipeline = OnlineTranslationPipeline(
            Detector(model),
            FakeMemory([knowledge()]),
            FakeWeb(),
            KnowledgeSynthesizer(model),
            Translator(model),
            Arbitrator(model),
        )

        result = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 最忠实。",
            }
        )

        self.assertEqual(result["arbitration"]["selected_candidate_id"], "direct_8B")
        self.assertEqual(result["final_translation"], "direct_8B 最忠实。")
        self.assertEqual(result["cot_result"], result["final_translation"])

    def test_memory_miss_searches_web_writes_valid_knowledge_and_translates_it(self):
        item = knowledge().to_dict()
        import json

        model = FakeModel([
            "直接翻译",
            json.dumps([item]),
            "我们完蛋了",
            '{"selected_candidate_id":"candidate_2","reason":"fits"}',
        ])
        memory = FakeMemory([])
        web = FakeWeb()
        pipeline = OnlineTranslationPipeline(
            Detector(model), memory, web, KnowledgeSynthesizer(model), Translator(model), Arbitrator(model)
        )
        result = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 直接译文",
            }
        )
        self.assertEqual(web.calls, 1)
        self.assertEqual(len(memory.added), 1)
        self.assertTrue(memory.added[0].knowledge_id.startswith("tk_en_zh_"))
        self.assertEqual(result["final_translation"], "我们完蛋了")
        self.assertEqual(
            result["online_pipeline_trace"]["memory_writes"],
            [memory.added[0].knowledge_id],
        )

    def test_mem0_adapter_stores_only_expression_and_structured_metadata(self):
        class RawMemory:
            def __init__(self): self.call = None
            def add(self, *args, **kwargs): self.call = (args, kwargs)

        raw = RawMemory()
        adapter = Mem0KnowledgeMemory("unused", "test", "/tmp/unused", memory=raw)
        adapter.add(knowledge())
        self.assertEqual(raw.call[0], ("cooked",))
        self.assertFalse(raw.call[1]["infer"])
        self.assertEqual(raw.call[1]["user_id"], "translation-knowledge:en:zh")
        self.assertIn("translation_knowledge", raw.call[1]["metadata"])
        self.assertEqual(
            raw.call[1]["metadata"]["translation_knowledge"]["target_equivalents"],
            ["完蛋了", "陷入严重困境"],
        )

    def test_mem0_adapter_uses_v2_search_signature_and_filters_namespace(self):
        class RawMemory:
            def __init__(self): self.call = None
            def search(self, **kwargs):
                self.call = kwargs
                return {
                    "results": [
                        {
                            "score": 0.9,
                            "metadata": {"translation_knowledge": knowledge().to_dict()},
                        }
                    ]
                }

        raw = RawMemory()
        adapter = Mem0KnowledgeMemory("unused", "test", "/tmp/unused", memory=raw)
        found = adapter.search("cooked", "en", "zh", 3)
        self.assertEqual(
            raw.call,
            {
                "query": "cooked",
                "top_k": 3,
                "filters": {"user_id": "translation-knowledge:en:zh"},
            },
        )
        self.assertEqual([item.knowledge_id for item in found], ["tk_en_cooked_001"])

    def test_mem0_adapter_rejects_invalid_manually_constructed_record(self):
        class RawMemory:
            def add(self, *args, **kwargs):
                raise AssertionError("invalid record must not reach Mem0")

        invalid = TranslationKnowledge(
            **{**knowledge().__dict__, "schema_version": "999"}
        )
        adapter = Mem0KnowledgeMemory("unused", "test", "/tmp/unused", memory=RawMemory())
        with self.assertRaises(ValueError):
            adapter.add(invalid)

    def test_memory_search_error_falls_through_to_web_knowledge(self):
        import json

        model = FakeModel([
            "直接翻译",
            json.dumps([knowledge().to_dict()]),
            "我们完蛋了",
            '{"selected_candidate_id":"candidate_2","reason":"fits"}',
        ])
        memory = FakeMemory([], search_error=RuntimeError("memory unavailable"))
        web = FakeWeb()
        pipeline = OnlineTranslationPipeline(
            Detector(model), memory, web, KnowledgeSynthesizer(model), Translator(model), Arbitrator(model)
        )

        result = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 直接译文",
            }
        )

        self.assertEqual(result["final_translation"], "我们完蛋了")
        self.assertEqual(web.calls, 1)
        self.assertEqual(result["online_pipeline_trace"]["errors"][0]["stage"], "memory_search")

    def test_memory_write_error_keeps_synthesized_knowledge_for_current_request(self):
        import json

        model = FakeModel([
            "直接翻译",
            json.dumps([knowledge().to_dict()]),
            "我们完蛋了",
            '{"selected_candidate_id":"candidate_2","reason":"fits"}',
        ])
        memory = FakeMemory([], add_error=RuntimeError("write failed"))
        pipeline = OnlineTranslationPipeline(
            Detector(model), memory, FakeWeb(), KnowledgeSynthesizer(model), Translator(model), Arbitrator(model)
        )

        result = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 直接译文",
            }
        )

        self.assertEqual(result["final_translation"], "我们完蛋了")
        self.assertEqual(len(result["translation_candidates"]), 2)
        self.assertEqual(result["online_pipeline_trace"]["memory_writes"], [])
        self.assertEqual(result["online_pipeline_trace"]["errors"][0]["stage"], "memory_write")

    def test_web_failure_returns_direct_8b(self):
        model = FakeModel(["直接翻译"])
        pipeline = OnlineTranslationPipeline(
            Detector(model),
            FakeMemory([]),
            FakeWeb(error=RuntimeError("web unavailable")),
            KnowledgeSynthesizer(model),
            Translator(model),
            Arbitrator(model),
        )

        result = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 回退译文",
            }
        )

        self.assertEqual(result["final_translation"], "direct_8B 回退译文")
        self.assertEqual(result["arbitration"]["selected_candidate_id"], "direct_8B")
        self.assertEqual(result["online_pipeline_trace"]["errors"][0]["stage"], "web_search")

    def test_detector_failure_returns_direct_translation_without_online_calls(self):
        class FailingDetector:
            def from_existing(self, entry):
                raise RuntimeError("detector unavailable")

        model = FakeModel(["直接翻译"])
        memory = FakeMemory([])
        web = FakeWeb()
        pipeline = OnlineTranslationPipeline(
            FailingDetector(), memory, web, KnowledgeSynthesizer(model), Translator(model), Arbitrator(model)
        )

        result = pipeline.process(
            {"sentence": "We're cooked.", "direct_8B": "direct_8B 回退译文"}
        )

        self.assertEqual(result["final_translation"], "direct_8B 回退译文")
        self.assertEqual(memory.queries, [])
        self.assertEqual(web.calls, 0)
        self.assertEqual(result["online_pipeline_trace"]["errors"][0]["stage"], "detector")

    def test_synthesis_failure_returns_direct_translation(self):
        class FailingSynthesizer:
            def synthesize(self, *args):
                raise RuntimeError("synthesis unavailable")

        model = FakeModel(["直接翻译"])
        pipeline = OnlineTranslationPipeline(
            Detector(model),
            FakeMemory([]),
            FakeWeb(),
            FailingSynthesizer(),
            Translator(model),
            Arbitrator(model),
        )

        result = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 回退译文",
            }
        )

        self.assertEqual(result["final_translation"], "direct_8B 回退译文")
        self.assertEqual(
            result["online_pipeline_trace"]["errors"][0]["stage"],
            "knowledge_synthesis",
        )

    def test_knowledge_translation_and_arbitration_errors_fall_back_to_direct(self):
        translating_model = FakeModel(["直接翻译"])
        pipeline = OnlineTranslationPipeline(
            Detector(translating_model),
            FakeMemory([knowledge()]),
            FakeWeb(),
            KnowledgeSynthesizer(translating_model),
            Translator(translating_model),
            Arbitrator(translating_model),
        )
        translated = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 回退译文",
            }
        )
        self.assertEqual(translated["final_translation"], "direct_8B 回退译文")
        self.assertEqual(translated["online_pipeline_trace"]["errors"][0]["stage"], "knowledge_translation")

        arbitration_model = FakeModel(["直接翻译", "我们完蛋了", "not json"])
        pipeline = OnlineTranslationPipeline(
            Detector(arbitration_model),
            FakeMemory([knowledge()]),
            FakeWeb(),
            KnowledgeSynthesizer(arbitration_model),
            Translator(arbitration_model),
            Arbitrator(arbitration_model),
        )
        arbitrated = pipeline.process(
            {
                "sentence": "We're cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "direct_8B 回退译文",
            }
        )
        self.assertEqual(arbitrated["final_translation"], "direct_8B 回退译文")
        self.assertEqual(arbitrated["online_pipeline_trace"]["errors"][0]["stage"], "arbitration")


class ServiceAndSchemaTests(unittest.TestCase):
    def test_cli_processes_items_concurrently_but_saves_input_order(self):
        class ConcurrentPipeline:
            def __init__(self):
                self.active = 0
                self.max_active = 0
                self.lock = threading.Lock()
                self.started = threading.Barrier(3)

            def process(self, entry):
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                try:
                    if entry["index"] < 3:
                        self.started.wait(timeout=2)
                    time.sleep((3 - entry["index"]) * 0.01)
                    return {**entry, "processed": True}
                finally:
                    with self.lock:
                        self.active -= 1

        pipeline = ConcurrentPipeline()
        data = [{"index": index} for index in range(4)]
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "results.json"
            output = _process_entries(
                data,
                pipeline,
                output_path,
                workers=3,
                checkpoint_interval=2,
                show_progress=False,
            )
            with output_path.open(encoding="utf-8") as handle:
                saved = json.load(handle)

        self.assertEqual([item["index"] for item in output], [0, 1, 2, 3])
        self.assertEqual(saved, output)
        self.assertEqual(pipeline.max_active, 3)

    def test_cli_progress_bar_tracks_each_completed_item(self):
        class Pipeline:
            @staticmethod
            def process(entry):
                return dict(entry)

        with (
            TemporaryDirectory() as directory,
            patch("online_pipeline.cli.tqdm") as progress_class,
        ):
            progress = progress_class.return_value.__enter__.return_value
            _process_entries(
                [{"index": 0}, {"index": 1}],
                Pipeline(),
                Path(directory) / "results.json",
                workers=2,
                checkpoint_interval=1,
                show_progress=True,
            )

        self.assertEqual(progress_class.call_args.kwargs["total"], 2)
        self.assertFalse(progress_class.call_args.kwargs["disable"])
        self.assertEqual(progress.update.call_count, 2)

    def test_tavily_query_contains_detector_reasoning(self):
        class Client:
            def __init__(self): self.query = None
            def search(self, **kwargs):
                self.query = kwargs["query"]
                return {"results": []}

        client = Client()
        service = TavilySearch("unused", client_factory=lambda _key: client)

        service.search("cooked", "We're cooked.", "en", "zh", "It signals likely defeat.")

        self.assertIn("We're cooked.", client.query)
        self.assertIn("It signals likely defeat.", client.query)
        self.assertIn("translated naturally into zh", client.query)
        self.assertIn("without a literal calque", client.query)

    def test_tavily_rotates_starting_key_between_successful_searches(self):
        calls = []

        class Client:
            def __init__(self, key): self.key = key
            def search(self, **kwargs):
                calls.append(self.key)
                return {"results": []}

        service = TavilySearch(["key-1", "key-2", "key-3"], client_factory=Client)
        for _ in range(4):
            service.search("cooked", "We're cooked.", "en", "zh", "")

        self.assertEqual(calls, ["key-1", "key-2", "key-3", "key-1"])

    def test_tavily_quota_failure_tries_next_key_and_cools_failed_key(self):
        from tavily.errors import UsageLimitExceededError

        calls = []

        class Client:
            def __init__(self, key): self.key = key
            def search(self, **kwargs):
                calls.append(self.key)
                if self.key == "exhausted":
                    raise UsageLimitExceededError("quota exhausted")
                return {"results": [{"url": "https://example.com", "content": "ok"}]}

        service = TavilySearch(
            ["exhausted", "available"],
            key_cooldown_seconds=300,
            client_factory=Client,
            clock=lambda: 100.0,
        )
        results = service.search("cooked", "We're cooked.", "en", "zh", "")
        service.search("cooked", "We're cooked.", "en", "zh", "")

        self.assertEqual(results[0]["content"], "ok")
        self.assertEqual(calls, ["exhausted", "available", "available"])

    def test_tavily_reports_when_all_keys_reject_request(self):
        from tavily.errors import InvalidAPIKeyError

        class Client:
            def __init__(self, key): self.key = key
            def search(self, **kwargs): raise InvalidAPIKeyError("invalid")

        service = TavilySearch(["bad-1", "bad-2"], client_factory=Client)
        with self.assertRaisesRegex(TavilyKeysExhaustedError, "all 2 available API keys"):
            service.search("cooked", "We're cooked.", "en", "zh", "")

    def test_concurrent_tavily_retries_each_keep_a_complete_key_order(self):
        from tavily.errors import UsageLimitExceededError

        barrier = threading.Barrier(2)
        local = threading.local()
        calls: dict[int, list[str]] = {}
        calls_lock = threading.Lock()

        class Client:
            def __init__(self, key): self.key = key
            def search(self, **kwargs):
                count = getattr(local, "count", 0)
                local.count = count + 1
                if count == 0:
                    barrier.wait(timeout=2)
                ident = threading.get_ident()
                with calls_lock:
                    calls.setdefault(ident, []).append(self.key)
                raise UsageLimitExceededError("quota exhausted")

        service = TavilySearch(
            ["key-1", "key-2", "key-3", "key-4"],
            key_cooldown_seconds=0,
            client_factory=Client,
        )

        def search():
            with self.assertRaises(TavilyKeysExhaustedError):
                service.search("cooked", "We're cooked.", "en", "zh", "")

        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(lambda _value: search(), range(2)))

        self.assertEqual(len(calls), 2)
        for attempted_keys in calls.values():
            self.assertEqual(len(attempted_keys), 4)
            self.assertEqual(set(attempted_keys), {"key-1", "key-2", "key-3", "key-4"})

    def test_resolve_tavily_keys_supports_multi_key_env_and_file(self):
        with TemporaryDirectory() as directory:
            path = os.path.join(directory, "keys.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('["file-1", "file-2", "file-1"]')
            with patch.dict(os.environ, {"TAVILY_API_KEYS": '["env-1", "env-2"]'}, clear=True):
                self.assertEqual(resolve_tavily_api_keys(None, None), ["env-1", "env-2"])
                self.assertEqual(
                    resolve_tavily_api_keys(["cli-1"], path),
                    ["cli-1", "file-1", "file-2"],
                )
            with (
                patch.dict(os.environ, {"TAVILY_API_KEY": "legacy-single"}, clear=True),
                patch("online_pipeline.cli.DEFAULT_TAVILY_KEYS_FILE", Path(path)),
            ):
                self.assertEqual(
                    resolve_tavily_api_keys(None, None),
                    ["legacy-single", "file-1", "file-2"],
                )

    def test_parse_translation_adapters_supports_multiple_directions(self):
        self.assertEqual(
            parse_translation_adapters(
                ["en:zh=qwen3-en-zh", " JA_JP : zh_CN = qwen3-ja-zh "]
            ),
            {
                ("en", "zh"): "qwen3-en-zh",
                ("ja-jp", "zh-cn"): "qwen3-ja-zh",
            },
        )

    def test_parse_translation_adapters_rejects_invalid_or_duplicate_routes(self):
        with self.assertRaisesRegex(ValueError, "SOURCE:TARGET=MODEL"):
            parse_translation_adapters(["en-zh-adapter"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_translation_adapters(["en:zh=first", "EN:ZH=second"])

    def test_translator_adapter_route_uses_exact_then_base_language_fallback(self):
        base_model = FakeModel(["base-only mode", "base fallback"])
        generic_adapter = FakeModel(["generic adapter"])
        specific_adapter = FakeModel(["specific adapter"])
        translator = Translator(
            base_model,
            adapter_models={
                ("en", "zh"): generic_adapter,
                ("en-GB", "zh-CN"): specific_adapter,
            },
        )

        self.assertEqual(
            translator.translate("one", "en-GB", "zh-CN", use_adapter=True),
            "specific adapter",
        )
        self.assertEqual(
            translator.translate("two", "en-US", "zh-TW", use_adapter=True),
            "generic adapter",
        )
        self.assertEqual(
            translator.translate("three", "en", "zh", use_adapter=False),
            "base-only mode",
        )
        self.assertEqual(
            translator.translate("four", "fr", "zh", use_adapter=True),
            "base fallback",
        )

    def test_schema_rejects_structural_and_task_mismatches(self):
        base = knowledge().to_dict()
        invalid_values = []

        missing = deepcopy(base)
        missing.pop("sense")
        invalid_values.append(missing)

        aliases_string = deepcopy(base)
        aliases_string["aliases"] = "cooked"
        invalid_values.append(aliases_string)

        unsupported_version = deepcopy(base)
        unsupported_version["schema_version"] = "999"
        invalid_values.append(unsupported_version)

        wrong_definition_language = deepcopy(base)
        wrong_definition_language["definition_lang"] = "zh"
        invalid_values.append(wrong_definition_language)

        wrong_target_language = deepcopy(base)
        wrong_target_language["target_lang"] = "ja"
        invalid_values.append(wrong_target_language)

        no_target_equivalents = deepcopy(base)
        no_target_equivalents["target_equivalents"] = []
        invalid_values.append(no_target_equivalents)

        wrong_expression = deepcopy(base)
        wrong_expression["expression"] = "spill the tea"
        invalid_values.append(wrong_expression)

        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                TranslationKnowledge.from_dict(
                    value,
                    expected_expression="cooked",
                    expected_source_lang="en",
                    expected_definition_lang="en",
                    expected_target_lang="zh",
                )

    def test_schema_accepts_detected_expression_as_alias_of_canonical_expression(self):
        value = knowledge().to_dict()
        value["aliases"] = ["we're cooked"]
        item = TranslationKnowledge.from_dict(
            value,
            expected_expression="We're cooked",
            expected_source_lang="en",
            expected_definition_lang="en",
            expected_target_lang="zh",
        )
        self.assertEqual(item.expression, "cooked")

    def test_synthesizer_requests_and_validates_bilingual_knowledge(self):
        import json

        raw_item = knowledge("model-local-id").to_dict()

        class RecordingModel:
            def __init__(self): self.messages = None
            def complete(self, messages, *, temperature=0.0):
                self.messages = messages
                return json.dumps([raw_item], ensure_ascii=False)

        model = RecordingModel()
        service = KnowledgeSynthesizer(model)
        items = service.synthesize(
            "cooked",
            "We're cooked.",
            "en",
            "zh",
            "It signals likely defeat.",
            [{"url": "https://example.com/cooked", "title": "Source", "content": "Meaning"}],
        )

        self.assertEqual(items[0].target_equivalents, ["完蛋了", "陷入严重困境"])
        self.assertEqual(items[0].target_lang, "zh")
        self.assertTrue(items[0].knowledge_id.startswith("tk_en_zh_"))
        self.assertIn("Target language: zh", model.messages[1]["content"])
        self.assertIn("source imagery must be discarded", model.messages[1]["content"])

    def test_knowledge_translation_forbids_literal_source_imagery(self):
        class RecordingModel:
            def __init__(self): self.messages = None
            def complete(self, messages, *, temperature=0.0):
                self.messages = messages
                return "我们完蛋了。"

        model = RecordingModel()
        result = Translator(model).translate(
            "We're cooked.",
            "en",
            "zh",
            knowledge(),
            completeness_reference="我们处境不妙。",
        )

        self.assertEqual(result, "我们完蛋了。")
        prompt = "\n".join(message["content"] for message in model.messages)
        self.assertIn("Target equivalents: 完蛋了, 陷入严重困境", prompt)
        self.assertIn("upstream detector and may be imperfect", prompt)
        self.assertIn("fallible evidence", prompt)
        self.assertNotIn("as binding", prompt)
        self.assertIn("Do not retain source-language lexical imagery", prompt)
        self.assertIn("不要保留烹饪意象", prompt)
        self.assertIn("Translate the complete source sentence from scratch", prompt)
        self.assertNotIn("我们处境不妙。", prompt)
        self.assertIn("not an idiom gloss", prompt)

    def test_adapter_translation_requires_supplied_knowledge_without_changing_base_prompt(self):
        class RecordingModel:
            def __init__(self, output):
                self.output = output
                self.messages = None

            def complete(self, messages, *, temperature=0.0):
                self.messages = messages
                return self.output

        base_model = RecordingModel("我们完蛋了。")
        adapter_model = RecordingModel("我们彻底完蛋了。")
        translator = Translator(
            base_model,
            adapter_models={("en", "zh"): adapter_model},
        )

        translator.translate(
            "We're cooked.",
            "en",
            "zh",
            knowledge(),
            completeness_reference="我们处境不妙。",
            use_adapter=False,
        )
        translator.translate(
            "We're cooked.",
            "en",
            "zh",
            knowledge(),
            completeness_reference="我们处境不妙。",
            use_adapter=True,
        )

        base_prompt = "\n".join(message["content"] for message in base_model.messages)
        adapter_prompt = "\n".join(message["content"] for message in adapter_model.messages)
        self.assertIn("fallible evidence", base_prompt)
        self.assertIn("ignore it when it conflicts", base_prompt)
        self.assertNotIn("Knowledge-use requirements", base_prompt)
        self.assertIn("Knowledge-use requirements", adapter_prompt)
        self.assertIn("You must use them", adapter_prompt)
        self.assertIn("Use the supplied Sense as the intended meaning", adapter_prompt)
        self.assertIn("Follow the Translation guidance", adapter_prompt)
        self.assertIn("Make the knowledge visibly effective", adapter_prompt)
        self.assertNotIn("fallible evidence", adapter_prompt)
        self.assertNotIn("ignore it when it conflicts", adapter_prompt)

    def test_knowledge_translation_retries_phrase_only_output_with_specific_feedback(self):
        class RecordingModel:
            def __init__(self):
                self.messages = []
                self.outputs = iter(["完蛋了", "在无视所有警告之后，我们知道自己彻底完蛋了。"])

            def complete(self, messages, *, temperature=0.0):
                self.messages.append(messages)
                return next(self.outputs)

        model = RecordingModel()
        result = Translator(model).translate(
            "After ignoring every warning, we knew that we were cooked.",
            "en",
            "zh",
            knowledge(),
            completeness_reference="在无视所有警告之后，我们知道自己彻底陷入了困境。",
        )

        self.assertEqual(result, "在无视所有警告之后，我们知道自己彻底完蛋了。")
        self.assertEqual(len(model.messages), 2)
        repair_prompt = model.messages[1][1]["content"]
        self.assertNotIn("Previous invalid output", repair_prompt)
        self.assertIn("only a target-language idiom equivalent", repair_prompt)
        self.assertNotIn("materially shorter", repair_prompt)
        self.assertIn("Translate the whole source sentence again from scratch", repair_prompt)
        self.assertNotIn("在无视所有警告之后，我们知道自己彻底陷入了困境。", repair_prompt)

    def test_knowledge_translation_accepts_concise_non_equivalent_output(self):
        class RecordingModel:
            def __init__(self):
                self.calls = 0

            def complete(self, messages, *, temperature=0.0):
                self.calls += 1
                return "我热死了。"

        model = RecordingModel()
        result = Translator(model).translate(
            "I'm hotter than a Laredo parking lot.",
            "en",
            "zh",
            knowledge(),
            completeness_reference="我比拉雷多的停车场还要热。",
        )

        self.assertEqual(result, "我热死了。")
        self.assertEqual(model.calls, 1)

    def test_knowledge_translation_rejects_repeated_wrong_language_output(self):
        model = FakeModel([
            "Uncle Tom stopped working only when he died.",
            "Uncle Tom only stopped working when he died in battle.",
        ])

        with self.assertRaisesRegex(ValueError, "not in Chinese"):
            Translator(model).translate(
                "Uncle Tom only stopped working when he bit the dust.",
                "en",
                "zh",
                knowledge(),
                completeness_reference="汤姆叔叔直到去世才停止工作。",
            )

    def test_pipeline_discards_invalid_knowledge_candidate_and_falls_back_to_direct_8b(self):
        model = FakeModel(["这是完整的直接译文。", "完蛋了", "完蛋了"])
        pipeline = OnlineTranslationPipeline(
            Detector(model),
            FakeMemory([knowledge()]),
            FakeWeb(),
            KnowledgeSynthesizer(model),
            Translator(model),
            Arbitrator(model),
        )

        result = pipeline.process(
            {
                "sentence": "After ignoring every warning, we knew that we were cooked.",
                "detect_idiom": ["cooked"],
                "direct_8B": "这是 direct_8B 完整译文。",
            }
        )

        self.assertEqual(result["final_translation"], "这是 direct_8B 完整译文。")
        self.assertEqual(len(result["translation_candidates"]), 1)
        self.assertEqual(
            result["online_pipeline_trace"]["errors"][0]["stage"],
            "knowledge_translation",
        )
        self.assertIn(
            "failed quality checks",
            result["online_pipeline_trace"]["errors"][0]["message"],
        )

    def test_arbitrator_anonymizes_provenance_but_exposes_semantic_knowledge(self):
        class RecordingModel:
            def __init__(self): self.messages = None
            def complete(self, messages, *, temperature=0.0):
                self.messages = messages
                return '{"selected_candidate_id":"candidate_2","reason":"natural"}'

        model = RecordingModel()
        candidates = [
            TranslationCandidate(candidate_id="c0", translation="引发了蜂窝之乱"),
            TranslationCandidate(
                candidate_id="c1",
                translation="引起了一场轩然大波",
                knowledge_id="private-storage-id",
                sense="to cause an upheaval",
                target_equivalents=["引起轩然大波"],
                translation_guidance="不要保留 hornet 或 nest 的字面意象。",
                register="informal",
                cultural_note="This image describes provoking widespread trouble.",
            ),
        ]

        decision = Arbitrator(model).select(
            "The lawyer stirred up a hornet's nest.",
            "stir up a hornet's nest",
            "en",
            "zh",
            candidates,
            detector_reasoning="The phrase may describe creating serious trouble.",
        )

        self.assertEqual(decision.selected_candidate_id, "c1")
        self.assertEqual(decision.final_translation, "引起了一场轩然大波")
        prompt = "\n".join(message["content"] for message in model.messages)
        self.assertNotIn("private-storage-id", prompt)
        self.assertIn("不要保留 hornet 或 nest 的字面意象", prompt)
        self.assertIn('"retrieved_sense": "to cause an upheaval"', prompt)
        self.assertIn('"target_equivalents": [', prompt)
        self.assertIn('"register": "informal"', prompt)
        self.assertIn("This image describes provoking widespread trouble.", prompt)
        self.assertIn("The phrase may describe creating serious trouble.", prompt)
        self.assertIn('"knowledge": null', prompt)
        self.assertIn('"candidate_id": "candidate_1"', prompt)
        self.assertIn("引发了蜂窝之乱", prompt)
        self.assertIn('"candidate_id": "candidate_2"', prompt)
        self.assertNotIn('"candidate_id": "c0"', prompt)
        self.assertNotIn('"candidate_id": "c1"', prompt)
        self.assertIn("Step 1 - Sense correctness and source fidelity", prompt)
        self.assertIn("Step 2 - Translation quality", prompt)
        self.assertIn("fallible evidence, not ground truth", prompt)
        self.assertIn("Do not rewrite, merge", prompt)
        self.assertIn("do not create a new translation", prompt)
        self.assertIn("Do not return a rewritten translation", prompt)
        self.assertIn("neither generation method nor model", prompt)

    def test_arbitrator_can_select_c0_verbatim(self):
        model = FakeModel(
            ['{"selected_candidate_id":"candidate_1","reason":"most faithful",'
             '"final_translation":"ignored rewrite"}']
        )

        decision = Arbitrator(model).select(
            "We're cooked.",
            "cooked",
            "en",
            "zh",
            [TranslationCandidate(candidate_id="c0", translation="我们被煮熟了。")],
        )

        self.assertEqual(decision.selected_candidate_id, "c0")
        self.assertEqual(decision.final_translation, "我们被煮熟了。")


if __name__ == "__main__":
    unittest.main()
