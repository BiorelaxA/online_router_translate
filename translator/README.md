# Knowledge-Conditioned Robust Translator

`build_sft_data.py` converts `data/SlangDIT/slang.train.cot.jsonl` into
translation-only ShareGPT data for LLaMAFactory. A strong OpenAI-compatible
model is used to derive A's correct Chinese target equivalents, translation
guidance, register, and cultural note, and to create one plausible
context-mismatched hard negative for C.
Rows marked `No slang` are filtered before batching and never sent to the
builder model.

Every source record is first constructed and audited as exactly one paired A/C
group:

| Variant | External knowledge | Target |
| --- | --- | --- |
| A | Original explanation as `Sense` + model-derived correct remaining fields | Original annotated translation |
| C | Model-built, plausible but context-conflicting knowledge | The same original annotated translation |

The original `Slang Term`, `Explanation`, and `Translation` fields are immutable:
the builder model neither rewrites nor returns them. For A, it adds correct
`target_equivalents`, `translation_guidance`, `register`, and `cultural_note`;
the exporter always copies the original `Explanation` verbatim into `Sense`.
A and C therefore expose exactly the same five knowledge fields and the same
original annotated expression, so the controlled difference is whether the
supplied knowledge agrees with the complete source context. The original
expression may be a lemma whose surface form is inflected in the source; it is
therefore not required to be a byte-for-byte source substring. The hard
negative's audit labels and conflict explanation are kept in the audit file and
are never exposed in the SFT prompt.

The final train and validation exports use an exact **2A:1C** ratio. For every
two deterministically selected source records, both A examples and one C example
are retained. C is downsampled only during export: complete A/C pairs remain in
the resumable cache and audit file, and no duplicate A examples are introduced.
If a split has an odd source count, one deterministic record is omitted from
that SFT split so the ratio remains exact.

## 1. Preview and pilot

Set credentials in the environment; API keys are never accepted as CLI values
and are never written to request logs.

```bash
export OPENAI_API_KEY='...'
export OPENAI_BASE_URL='https://your-provider.example/v1'
export OPENAI_MODEL='your-strong-model'

python translator/build_sft_data.py --dry-run --batch-size 4

python translator/build_sft_data.py \
  --limit 32 \
  --batch-size 4 \
  --workers 8
```

Inspect these pilot artifacts before scaling up:

- `translator/data/slang.train.kcrt.ac.audit.jsonl`: original annotation and
  translation, hard negative, error type, and conflict reason.
- `translator/data/slang.train.kcrt.ac.sft.jsonl`: actual training prompts and
  translation-only targets.
- `translator/data/slang.train.kcrt.ac.summary.json`: completion and A/C counts.

Every API attempt, including parse failures, HTTP errors, and retries, is logged
under `api_logs/calls/<model>/...` via `local_api_logger`. The resumable cache is
`translator/data/slang.train.kcrt.ac.cache.jsonl`; every successful batch is
flushed and fsynced immediately.

## 2. Complete the build

Rerun without `--limit`; already cached source records are skipped. Requests
are batched and batches run concurrently.

```bash
python translator/build_sft_data.py \
  --batch-size 8 \
  --workers 16
```

The current 79,960-row source contains 30,409 idiom-annotated rows. With batch
size 8, a clean full pass is approximately 3,802 API requests. The remaining
49,551 `No slang` rows require no calls and produce no SFT examples. Use
`--request-delay` if the provider has a strict request-rate limit. Use
`--no-response-format` only if the gateway does not support OpenAI JSON mode. A
changed builder model or prompt version does not silently reuse incompatible
cache entries.

To regenerate exported files without making calls:

```bash
python translator/build_sft_data.py --export-only
```

`--restart` deliberately removes the resumable cache and rebuilds from scratch.
It should not be used for normal retries.

## 3. Prompt and loss target

Each training example uses the exact same system prompt, user prompt builder,
and knowledge formatter as `online_pipeline.services.Translator`. In particular,
both A and C explicitly tell the model that detector output and external
knowledge may be wrong, to check the complete source context, to use matching
knowledge, to ignore conflicting knowledge, and to treat target equivalents as
candidate renderings of the expression span rather than complete answers.

The knowledge block has one fixed shape in both variants:

```text
Expression: ...
Sense: ...
Target equivalents: ...
Translation guidance: ...
Register: ...
Cultural note: ...
```

For A, `Sense` is the original `Explanation` copied verbatim and the other four
fields are model-derived and context-correct. For C, all five fields describe a
model-built wrong interpretation and remain internally consistent, while the
target is nevertheless the same original correct sentence translation. Neither
variant is a no-knowledge example. The assistant turn contains only the original
Chinese translation. The training config explicitly sets
`train_on_prompt: false`, so SFT loss is computed on the assistant translation,
not on the source/knowledge prompt.

The deterministic validation split is made by normalized source text before
A/C expansion. This prevents both variants of one record and duplicate source
sentences at different input rows from leaking across train and validation
files.

For an even-sized split with `N` successfully built idiom records, the exporter
produces `N` A examples and `N/2` C examples. An odd-sized split omits one
deterministically chosen source instead of duplicating data. With the current
2% source-grouped split, a complete build exports 29,830 A + 14,915 C = 44,745
training examples and 578 A + 289 C = 867 validation examples. All 30,409
completed source records remain present in the cache and audit output.

## 4. Train with LLaMAFactory

After the summary reports all 30,409 idiom sources complete and the audit sample has
been reviewed, make sure the installed dependency versions satisfy the local
LLaMAFactory checkout (in particular its `transformers` constraint), then run:

```bash
llamafactory-cli train translator/train/qwen3_8b_lora_sft.yaml
```

The provided config follows the locally installed LLaMAFactory 0.9.6 format,
uses only the registered `kcrt_ac_train` and `kcrt_ac_validation` datasets, uses
the local Qwen3-8B base model, and selects `template: qwen3` with
`enable_thinking: false` to match the online API's chat-template behavior. It
trains rank-16 LoRA adapters on all linear modules for one epoch by default and evaluates on the
source-text-grouped validation file. The output directory contains adapter
weights rather than a standalone merged model. Adjust global batch size and
DeepSpeed settings to the available GPUs before launching a full run.
