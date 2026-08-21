## Mem0 + Tavily 在线知识 Pipeline

新版实现位于 `online_pipeline/`，完整设计见
[`ONLINE_TRANSLATION_KNOWLEDGE_FRAMEWORK.md`](ONLINE_TRANSLATION_KNOWLEDGE_FRAMEWORK.md)。它只用 Detector
找到的表达查询 Mem0；命中时逐义翻译，未命中时才调用 Tavily，并把验证后的双语翻译知识写回
Mem0。知识除源语释义外还保存目标语推荐表达及翻译指导。

### Mem0 / Web 检索相关文件

| 文件 | 作用 |
| :--- | :--- |
| `online_pipeline/memory.py` | Mem0 的写入、按源语/目标语 namespace 检索、分数过滤与反序列化 |
| `online_pipeline/mem0_adapters.py` | 将项目训练好的 SentenceTransformer embedding 接入 Mem0 |
| `online_pipeline/services.py` | Tavily 查询构造、Web 证据清洗与知识合成 |
| `online_pipeline/schemas.py` | 写入 Mem0 前的 `TranslationKnowledge` schema 校验 |
| `online_pipeline/pipeline.py` | Memory hit/miss、Web 回退、写入隔离及翻译仲裁流程 |
| `online_pipeline/cli.py` | 在线 Pipeline 命令行入口 |
| `tests/test_online_pipeline.py` | Mem0、Tavily、异常回退和 schema 的离线单元测试 |

Mem0 和 Tavily 本身不需要训练：Mem0 使用
`model/qwen3-8b-Embedding-finetuned-new/final` 中已训练的 embedding；Tavily 是在线 Web 搜索服务。
如需重新训练 Mem0 使用的 embedding，见[检索嵌入模型训练](#检索嵌入模型训练)。

安装新增依赖：

```bash
pip install -r requirement.txt
```

先启动一个 OpenAI-compatible 模型服务。例如使用项目中的 Qwen3-8B：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve model/base/Qwen3-8B \
  --served-model-name qwen3-8b \
  --enable-prefix-caching
```

只使用 base model 时，后续 CLI 保持 `--translator-mode base`（也是默认值）即可。若要同时提供 base
与当前 `en → zh` LoRA，vLLM 需要以两个可请求的模型名暴露它们：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve model/base/Qwen3-8B \
  --served-model-name qwen3-8b \
  --enable-prefix-caching \
  --enable-lora \
  --lora-modules qwen3-8b-en-zh-lora=model/finetuned/qwen3_8b_kcrt_ac_lora_sft
```

这里的 LoRA 名称 `qwen3-8b-en-zh-lora` 是客户端请求使用的模型名，可以自行修改，但必须与下方
`--translation-adapter` 右侧保持一致。

设置 Tavily key，并从已有检测结果运行（已有 `detect_idiom` 时不会再次调用 Detector）。单 Key
配置保持兼容：

```bash
export TAVILY_API_KEY="your-key"
export MEM0_TELEMETRY=false
python -m online_pipeline.cli \
  --input eval/detect/result/detect_idiom.json \
  --output eval/translate/online_eval.json \
  --llm-model qwen3-8b \
  --embedding-model model/qwen3-8b-Embedding-finetuned-new/final \
  --source-lang en \
  --target-lang zh
```

上述命令默认仅使用 base model。要在 `en → zh` 的知识增强翻译阶段启用 LoRA，使用：

```bash
python -m online_pipeline.cli \
  --input eval/detect/result/detect_idiom.json \
  --output eval/translate/online_eval_en_zh_lora.json \
  --llm-model qwen3-8b \
  --translator-mode adapter \
  --translation-adapter en:zh=qwen3-8b-en-zh-lora \
  --embedding-model model/qwen3-8b-Embedding-finetuned-new/final \
  --source-lang en \
  --target-lang zh
```

语言方向由 `--source-lang` 和 `--target-lang` 决定。只有 Detector 找到非常规表达、MEM/Web 产生有效
知识且当前方向存在映射时，知识候选才请求对应 adapter；无表达时的 `c0`、未匹配到 adapter 的方向、
以及 `--translator-mode base` 均使用 base model。Detector、知识合成与 Arbitrator 始终使用
`--llm-model` 指定的 base model。

`--translation-adapter` 可以重复，便于未来增加其他方向；精确地区标签优先，未配置精确项时可回退到
通用语言项。例如：

```bash
--translation-adapter en:zh=qwen3-8b-en-zh-lora \
--translation-adapter ja:zh=qwen3-8b-ja-zh-lora \
--translation-adapter zh:en=qwen3-8b-zh-en-lora
```

此时 `en-US → zh-CN` 可以复用通用的 `en → zh` adapter，而没有映射的 `fr → zh` 会自动回退
base。输出的 `online_pipeline_trace.translation_routing` 会记录本次运行的模式、语言方向、是否存在匹配
adapter 以及本条数据是否实际调用 adapter，便于核查实验配置。

在线流水线默认用 4 个线程并行处理不同输入样本，使 vLLM 能够连续批处理并发请求；输出仍严格保持
输入顺序。进度条会显示已完成数量、已用时间、预计剩余时间和处理速度。实际测试可从 8 个线程开始：

```bash
python -m online_pipeline.cli \
  --input eval/detect/result/detect_idiom.json \
  --output eval/translate/online_eval_en_zh_lora.json \
  --llm-model qwen3-8b \
  --translator-mode adapter \
  --translation-adapter en:zh=qwen3-8b-en-zh-lora \
  --embedding-model model/qwen3-8b-Embedding-finetuned-new/final \
  --source-lang en \
  --target-lang zh \
  --workers 8 \
  --checkpoint-interval 10
```

`--workers 1` 可恢复串行执行，`--no-progress` 可关闭进度条。检查点由主线程按有序完成前缀原子写入，
因此并发完成顺序不会改变结果文件中的样本顺序；`--checkpoint-interval` 越大，保存开销越低，但中断时
可能丢失的尚未落盘结果也越多。并发数并非越大越快：应根据 vLLM 吞吐、Tavily 配额和显存占用逐步从
4、8、16 调整。

如果已有一次完整流水线结果，只想让当前仲裁逻辑重新比较顶层 `direct_8B` 与已保存的知识候选，无需重跑检测、
检索、知识生成和候选翻译：

```bash
python -m online_pipeline.rearbitrate \
  --input eval/translate/slang-testset-idiom.json \
  --output eval/translate/slang-testset-idiom-rearbitrated.json \
  --llm-model qwen3-8b \
  --source-lang en \
  --target-lang zh
```

该命令只读取每条记录的源句、检测结果、`direct_8B` 和已保存的 `translation_candidates`，并只连接
`--llm-base-url` 指定的仲裁模型；不会初始化 Mem0、Embedding 或 Tavily，也不会把 `reference`、
`direct_deepseek_v4_pro` 等字段发给模型。每条完成后都会原子写入检查点；若中断，使用完全相同的命令
并追加 `--resume` 即可从已有输出末尾继续。输入与输出路径必须不同，以保留原始候选。

多个 Tavily 账号可通过 JSON 数组环境变量配置：

```bash
export TAVILY_API_KEYS='["key-1", "key-2", "key-3"]'
```

也可以重复传入 `--tavily-api-key`，或使用
`--tavily-keys-file /path/to/keys.json`（文件内容为 JSON 字符串数组）。当上述配置均不存在时，程序会
自动读取 `tavily_mcp/tavily-proxy/keys.json`，因此当前 proxy 项目已有的 Key 可以直接复用。显式的
`--tavily-api-key` 或 `TAVILY_API_KEYS` 配置优先于该默认文件；旧的单值 `TAVILY_API_KEY` 会与默认
文件合并并去重，因此原有启动命令无需删除也能使用 proxy 中的其他 Key。

每次 Memory Miss 的搜索会轮换起始 Key；遇到 Tavily 返回额度耗尽（429）、无效 Key（401）或
禁止访问（403）时，会在同一次搜索内继续尝试其余 Key。失败 Key 默认冷却 300 秒，避免后续样本
反复消耗时间，可用 `--tavily-key-cooldown` 调整。日志只记录 Key 槽位及 Key 总数，不输出 Key 内容。

输出中的 `final_translation` 是仲裁实际选中的候选译文，`cot_result` 与它保持一致，可直接兼容现有
COMET 脚本。默认记忆保存在 `data/online_memory/qdrant/`。使用 `--frozen-memory` 可进行只读记忆实验；
用新的 `--collection` 名称可隔离不同 embedding 模型或实验设置。

知识候选与 `c0` 独立生成：`c0` 仅根据原文翻译，知识候选则只根据“原文 + 对应习语知识”从头
翻译完整句子，生成及修复提示词都不会向模型暴露 `c0`，从而避免候选退化成对 `c0` 的局部改写。
程序仍会在模型之外以 `c0` 的长度作为一项宽松的完整性参考。候选若只输出习语释义、严重短于完整
句子或中译任务仍以英文为主，会携带具体错误原因从原文重新翻译；默认最多尝试 2 次，可用
`--translation-attempts` 调整。重试后仍不合格的知识候选不会进入仲裁，流程安全回退到 `direct_8B`。
`c0` 仍保存在 `translation_candidates` 中供复现，但不再进入仲裁。只要存在合格的知识候选，仲裁就在
顶层 `direct_8B` 与 `c1...ck` 之间选择；若无合格知识候选或仲裁调用失败，则直接回退到 `direct_8B`。
这些候选 ID 只在流水线内部使用；调用仲裁模型时会统一映射为请求内临时编号
`candidate_1...candidate_n`，选中后再映射回内部 ID。Knowledge-Aware Arbitrator 会看到源句、检测表达式、
检测器 reasoning，以及每个知识候选的 `sense`、`target_equivalents`、`translation_guidance`、`register` 和
`cultural_note`；`direct_8B` 对应 `knowledge=null`，但仍完全有资格被选择。内部 ID、knowledge ID、生成
模型、候选来源和评测参考译文不会暴露。仲裁先核验知识 sense 是否符合完整源句并淘汰错误 sense，再在
语义成立的候选间比较忠实度、完整性和目标语言质量。模型只返回所选编号；最终译文由程序从对应候选原样
复制，不能改写或融合。旧结果文件没有保存的 `register`/`cultural_note` 无法回填，但已有的 sense、翻译
指导和 `online_pipeline_trace.detection.reasoning` 会在重新仲裁时保留并使用。

当前知识 schema 为 1.1，并按 `source_lang + target_lang` 隔离。例如 `en → zh` 的记录会保存
`target_equivalents` 与 `translation_guidance`。翻译器先判断这些可错的外部知识是否符合完整源句：
一致时利用，冲突时忽略；采用知识时不得机械保留源习语的字面意象，除非目标语言确有自然、惯用的
对应表达。旧 schema 1.0 记录不会被新版检索命中，升级后
建议重新运行以通过 Web 构建 1.1 记忆。

如果输入不含 `detect_idiom`，CLI 会使用同一个模型服务进行检测。也可以通过
`--detector-base-url` 和 `--detector-model` 连接单独部署的 SFT+DPO Detector。

### Mem0 / Web 检索测试

以下命令均从仓库根目录执行。离线单元测试使用 fake memory、fake Web 和 fake model，
不需要启动模型服务，也不会访问真实 Tavily 或写入真实 Qdrant。

```bash
# 全部在线 Pipeline 单元测试
python -m unittest discover -s tests -p 'test_online_pipeline.py' -v

# 只测试 Mem0 2.x 接口、expression-only 写入和 schema 写入校验
python -m unittest discover -s tests -p 'test_online_pipeline.py' -k mem0 -v

# 只测试 Tavily 查询是否包含源句与 detector reasoning
python -m unittest discover -s tests -p 'test_online_pipeline.py' -k tavily -v

# 只测试 Web miss、检索异常回退和写回流程
python -m unittest discover -s tests -p 'test_online_pipeline.py' -k web -v
```

真实连通性测试需要先启动上面的 OpenAI-compatible 模型服务，并设置至少一个有效的 Tavily key
（多 Key 配置方式同上）。
下面用一个全新的 collection 连续运行同一条样例：第一次应当出现 Mem0 miss，调用 Tavily 并写回；
第二次应当从 Mem0 命中且不再调用 Tavily。

```bash
export TAVILY_API_KEY="your-key"
ONLINE_SMOKE_ID="$(date +%Y%m%d_%H%M%S)"
ONLINE_MEMORY_PATH="data/online_memory/smoke_${ONLINE_SMOKE_ID}"
ONLINE_COLLECTION="translation_knowledge_smoke_${ONLINE_SMOKE_ID}"

python -m online_pipeline.cli \
  --input eval/detect/result/detect_idiom.json \
  --output /tmp/derea_online_first.json \
  --limit 1 \
  --llm-model qwen3-8b \
  --embedding-model model/qwen3-8b-Embedding-finetuned-new/final \
  --memory-path "$ONLINE_MEMORY_PATH" \
  --collection "$ONLINE_COLLECTION" \
  --source-lang en \
  --target-lang zh

python -m online_pipeline.cli \
  --input eval/detect/result/detect_idiom.json \
  --output /tmp/derea_online_second.json \
  --limit 1 \
  --llm-model qwen3-8b \
  --embedding-model model/qwen3-8b-Embedding-finetuned-new/final \
  --memory-path "$ONLINE_MEMORY_PATH" \
  --collection "$ONLINE_COLLECTION" \
  --source-lang en \
  --target-lang zh \
  --frozen-memory

python - <<'PY'
import json

with open("/tmp/derea_online_first.json", encoding="utf-8") as handle:
    first = json.load(handle)[0]["online_pipeline_trace"]
with open("/tmp/derea_online_second.json", encoding="utf-8") as handle:
    second = json.load(handle)[0]["online_pipeline_trace"]

assert first["web_searches"], "第一次运行没有触发 Tavily"
assert first["memory_writes"], "第一次运行没有写入 Mem0"
assert second["memory_queries"][0]["hit"], "第二次运行没有命中 Mem0"
assert not second["web_searches"], "Mem0 命中后仍调用了 Tavily"
print("OK: memory miss -> Tavily -> Mem0 write -> memory hit")
PY
```

若真实测试失败，先查看输出中的 `online_pipeline_trace.errors`：其中会区分
`memory_search`、`web_search`、`knowledge_synthesis`、`memory_write` 和
`knowledge_translation` 等失败阶段。最后一种会记录候选未通过完整性/目标语言检查的具体原因。

---

## 目录结构

```text
DeReA-hw/
├── data/
│   ├── LoML.json                  # 主输入数据（1290条，含英文句子、直接翻译、标签、参考翻译）
│   └── udKB.json                  # 非常规表达知识库（用于检索和构建FAISS索引）
├── benchmark/
│   └── emerging_slang.json        # 新兴俚语基准测试集
├── model/
│   ├── base/Qwen3-8B/             # 翻译模型（需自行放置）
│   ├── detect/qwen_dpo/           # 检测模型（SFT+DPO训练后的最终模型，需自行放置）
│   └── retrieval/
│       ├── qwen3-0.6b-finetuned-new/final/  # 检索嵌入模型（需自行放置）
│       └── index/udKB_index_0.6b.faiss      # FAISS索引（已提供）
├── detect/
│   ├── infer/detect_infer.py      # 旧版本，新版本在 eval/detect/detect.py
│   ├── train/
│   │   ├── sft/                   # SFT训练配置与数据注册
│   │   └── dpo/                   # DPO训练配置与数据注册
│   └── data_construct/            # 训练数据构造
├── embedding/
│   ├── data/pie_train_data_cleaned.json  # 嵌入模型训练数据
│   ├── train/
│   │   ├── data.py                # 训练数据处理脚本
│   │   ├── train.py               # 嵌入模型训练脚本
│   │   └── processed_dataset/     # 处理后的HuggingFace Dataset（已提供）
│   └── retrieve/
│       ├── faiss_set.py           # 构建FAISS索引
│       └── faiss_load.py          # 加载FAISS索引进行检索
├── eval/
│   ├── detect/
│   │   ├── detect.py              # 【Pipeline阶段1】检测脚本，自带评测指标
│   │   └── result/                # 检测结果输出目录
│   │       ├── detect_result.json
│   │       └── detect_idiom.json  # 含 detect_idiom 字段的结果（已提供示例）
│   ├── retrieval/
│   │   ├── faiss_load.py          # 【Pipeline阶段2】检索脚本
│   │   └── LoMI-linked.json       # 检索结果输出
│   ├── translate/
│   │   └── translate.py           # 【Pipeline阶段3】翻译脚本
│   ├── metric/
│   │   ├── comet/main.py          # COMET评估
│   │   └── LAJ/claude_all.py      # LLM评委评估
│   └── eval_infer.py              # 多策略对比推理
├── translate/main.py              # 翻译脚本（独立版本，路径需自行修改）
└── demo/app.py                    # Web演示（集成完整pipeline）
```

---

## 快速验证 Pipeline（检测→检索→翻译）

以下三步构成完整的评估流水线，所有命令从**仓库根目录**执行。

> **注意**：`eval/` 下的脚本中部分路径使用了 Windows 风格的 `\` 分隔符。如果在 Linux/Mac 上运行，需要将脚本中的路径分隔符改为 `/`。

### 阶段 1：检测（Detect）

**脚本**：`eval/detect/detect.py`

**功能**：使用检测模型判断每个句子是否包含非常规表达，输出检测标签和分析。

**脚本内配置**（第15-17行）：
```python
input_file_path = 'data/LoML.json'
output_file_path = 'eval/detect/result/LoML-result.json'
model_path = 'model/detect/qwen_dpo'
```

**运行**：
```bash
CUDA_VISIBLE_DEVICES=0 python eval/detect/detect.py
```

**输出**：
- 为每条数据添加 `detect_label`（Figurative / Without_Idiom）和 `dpo_eval_8B`（模型原始分析）
- 自动计算并打印 Precision、Recall、F1（因输入数据含 `label` 字段）
- 结果保存至 `eval/detect/result/LoML-result.json`

**解析 detect_idiom**：

检测输出中需要从 `dpo_eval_8B` 字段中提取具体的非常规表达列表（`detect_idiom`），以供下一阶段使用。该解析逻辑为：从 `***Output: ## YES ## 1.xxx` 格式中正则提取表达名称。仓库中 `eval/detect/result/detect_idiom.json` 已提供解析后的示例结果，可直接用于后续阶段验证。

若需自行解析，文件在 `detect/data_construct/deal.ipynb`，可参考其中的代码实现。

---

### 阶段 2：检索（Retrieval）

**脚本**：`eval/retrieval/faiss_load.py`

**功能**：对检测出的非常规表达，通过嵌入模型和 FAISS 索引从 `udKB.json` 知识库中检索 Top-3 相关条目。

**脚本内配置**（第9-27行）：
```python
model_path = "model/retrieval/qwen3-0.6b-finetuned-new/final"
index = faiss.read_index('model/retrieval/index/udKB_index_0.6b.faiss')
idiom_dict = json.load(open("data/udKB.json"))
input_path = "eval/detect/result/detect_result.json"   # 输入：含 detect_idiom 字段的检测结果
output_path = "eval/retrieval/LoMI-linked.json"        # 输出
```

> **注意**：输入文件需要包含 `detect_idiom` 字段。如果使用阶段1的直接输出，需先进行上述 detect_idiom 解析。也可直接使用已提供的 `eval/detect/result/detect_idiom.json` 作为输入（需修改脚本中 `input_path`）。

**运行**：
```bash
python eval/retrieval/faiss_load.py
```

**输出**：
- 为每条数据添加 `rag_info`（检索到的知识库条目列表）
- 结果保存至 `eval/retrieval/LoMI-linked.json`

---

### 阶段 3：翻译（Translate）

**脚本**：`eval/translate/translate.py`

**功能**：根据检测结果和检索知识，使用翻译模型生成最终翻译。

**脚本内配置**（第13-15行）：
```python
input_file_path = 'data/LoML.json'      # 需改为阶段2的输出路径
output_file_path = 'eval/translate/Cot_eval_new.json'
model_path = 'model/base/Qwen3-8B'
```

> **注意**：`input_file_path` 需修改为阶段2的输出文件（如 `eval/retrieval/LoMI-linked.json`），因为翻译脚本依赖 `detect_idiom`、`dpo_eval_8B`、`rag_info`、`direct_8b` 等字段。

**翻译策略**：
1. 若 `detect_idiom` 为空（未检测到非常规表达）→ 直接翻译
2. 若有 `detect_idiom` 且 `rag_info` 不为空 → 使用 RAG 增强翻译（含检测分析+知识库条目+直接翻译进行多轮推理）
3. 若有 `detect_idiom` 但 `rag_info` 为空 → 回退提示（让模型自行解释并翻译）

**运行**：
```bash
CUDA_VISIBLE_DEVICES=0 python eval/translate/translate.py
```

**输出**：
- 为每条数据添加 `cot_result`（最终翻译）
- 结果保存至 `eval/translate/Cot_eval_new.json`

---

## 完整 Pipeline 串联示例

```bash
# 阶段1：检测
CUDA_VISIBLE_DEVICES=0 python eval/detect/detect.py

# 中间步骤：解析 detect_idiom（如果detect.py未自动生成）
# 可使用 eval/detect/result/deal.ipynb 或自行编写脚本

# 阶段2：检索（确保输入文件包含 detect_idiom 字段）
python eval/retrieval/faiss_load.py

# 阶段3：翻译（确保输入文件包含 detect_idiom + rag_info + dpo_eval_8B + direct_8b）
CUDA_VISIBLE_DEVICES=0 python eval/translate/translate.py
```

如果只想快速验证检索+翻译阶段，可直接使用已有的中间结果 `eval/detect/result/detect_idiom.json` 作为起点。

---

## 一键 Web 演示

`demo/app.py` 集成了完整的三阶段流水线（含 detect_idiom 自动解析），无需手动串联：

```bash
python demo/app.py
# 打开 http://127.0.0.1:7860
```

默认处理 `data/LoML.json` 的前5条数据，结果保存在 `demo/outputs/`。

---

## 检测模型训练

检测模型基于 Qwen3-8B，采用 **SFT → DPO** 两阶段训练，使用 LLaMA-Factory 框架训练框架。

### 第一阶段：SFT（监督微调）

| 项目 | 路径 |
| :--- | :--- |
| 训练配置 | `detect/train/sft/sft/qwen3_full_sft.yaml` |
| 数据注册 | `detect/train/sft/data/dataset_info.json` |
| DeepSpeed 配置 | `detect/train/sft/deepseed/sd_z3_config.json` |

**训练命令**：
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 FORCE_TORCHRUN=1 llamafactory-cli train detect/train/sft/sft/qwen3_full_sft.yaml
```

### 第二阶段：DPO（直接偏好优化）

| 项目 | 路径 |
| :--- | :--- |
| 训练配置 | `detect/train/dpo/dpo/qwen3_lora_dpo.yaml` |
| 数据注册 | `detect/train/dpo/data/dataset_info.json` |
| DeepSpeed 配置 | `detect/train/dpo/deepseed/sd_z3_config.json` |

**训练命令**：
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 FORCE_TORCHRUN=1 llamafactory-cli train detect/train/dpo/dpo/qwen3_lora_dpo.yaml
```

**训练完成后**：将 DPO 训练的最终模型放置到 `model/detect/qwen_dpo/`。

---

## 检索嵌入模型训练

### 数据处理

**脚本**：`embedding/train/data.py`

将原始训练数据（`embedding/data/pie_train_data_cleaned.json`）转换为 SentenceTransformer 训练所需的 `anchor`/`positive` 格式，输出为 HuggingFace Dataset。

```bash
python embedding/train/data.py
```

> 脚本内 `INPUT_FILE` 和 `OUTPUT_PATH` 需修改为实际路径。仓库中已提供处理后的数据集 `embedding/train/processed_dataset/`，可跳过此步。

### 训练

`embedding/train/train.py` 中的模型、数据及输出路径是相对于 `embedding/train/` 解析的，
因此从仓库根目录使用以下命令：

```bash
(
  cd embedding/train
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    CUDA_VISIBLE_DEVICES=0,1,2,3 \
    deepspeed --num_gpus=4 train.py
)
```

训练完成后的模型保存到 `model/qwen3-8b-Embedding-finetuned-new/final/`，该目录可直接传给
在线 Pipeline 的 `--embedding-model`。Mem0 会通过 `online_pipeline/mem0_adapters.py`
使用同样的归一化方式生成检索向量。

### 构建 FAISS 索引

**脚本**：`embedding/retrieve/faiss_set.py`

使用训练好的嵌入模型对 `data/udKB.json` 中的所有条目编码并构建 FAISS 索引。

```bash
python embedding/retrieve/faiss_set.py
```

---

## 输入数据格式

`data/LoML.json` 为 JSON 列表，每条数据包含：

| 字段 | 必填 | 说明 |
| :--- | :--- | :--- |
| `sentence` | 是 | 原始英文句子 |
| `direct_8b` | 否 | 模型直接翻译结果（翻译阶段使用） |
| `label` | 否 | 标注标签：`Figurative` 或 `Without_Idiom`（用于评估） |
| `reference` / `reference_zh` | 否 | 中文参考翻译（用于评估） |

Pipeline 各阶段会追加以下字段：

| 字段 | 产生阶段 | 说明 |
| :--- | :--- | :--- |
| `detect_label` | 检测 | 模型预测标签 |
| `dpo_eval_8B` | 检测 | 模型原始检测分析文本 |
| `detect_idiom` | 检测（解析） | 提取出的非常规表达列表 |
| `rag_info` | 检索 | 从知识库检索到的相关条目 |
| `cot_result` | 翻译 | 最终翻译结果 |

---
## 注意事项

1. **路径分隔符**：`eval/` 下部分脚本使用 Windows 风格 `\` 路径，在 Linux/Mac 上运行需改为 `/`。
2. **从仓库根目录运行**：所有脚本使用相对路径，请确保从项目根目录执行命令。
3. **已有中间结果**：`eval/detect/result/detect_idiom.json` 包含已完成检测+解析的数据，可直接用于验证检索和翻译阶段。
