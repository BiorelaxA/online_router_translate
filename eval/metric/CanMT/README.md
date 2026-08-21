# CanMT evaluation

`canmt_all.py` applies the five public CanMT LLM-as-a-judge dimensions to one
or more translation fields:

- Contextual Accuracy
- Cultural Adaptation
- Fidelity
- Functional Equivalence
- Naturalness

Each candidate is judged independently on the original 1–7 rubric. Every API
attempt, including failed and retried calls, is recorded under the project
`api_logs/` directory through `local_api_logger`. API keys are read only from
an environment variable and are never included in the log payload.

## Current slang evaluation

```bash
export OPENAI_API_KEY='...'

python eval/metric/CanMT/canmt_all.py \
  --input eval/translate/slang-testset-idiom-rearbitrated-knowledge-aware.json \
  --base-url https://yibuapi.com/v1 \
  --model gpt-5-mini \
  --workers 16
```

The defaults for this project are:

- source: `sentence`
- reference: `direct_deepseek_v4_pro`
- CSI: `idiom`
- candidates: `final_translation direct_8B`
- language direction: `en` to `zh`

Use `--source-field`, `--reference-field`, `--csi-field`, `--candidates`,
`--source-lang`, and `--target-lang` to override them. The input may be a JSON
array or JSONL file.

Run a small validation first:

```bash
python eval/metric/CanMT/canmt_all.py \
  --base-url https://your-provider.example/v1 \
  --model your-judge-model \
  --limit 10
```

Rerunning the same command resumes only missing, invalid, or mismatched-model
evaluations. Use `--overwrite` to deliberately rescore everything. If a
gateway rejects OpenAI's JSON response mode, pass `--no-response-format`.
No temperature or token-limit parameter is sent by default, which keeps the
request compatible with thinking/reasoning models. Set `--max-tokens` only
when the selected endpoint supports that parameter.

Running all five dimensions for the default 1,253 records and two candidates
requires 12,530 successful judge calls. `--workers` controls concurrency;
`--request-delay` can be used to respect provider rate limits.
