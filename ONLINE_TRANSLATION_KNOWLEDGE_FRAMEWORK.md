# 基于 Mem0 与 Tavily 的在线文化负载词翻译框架

## 1. 研究目标

系统希望解决静态知识库的两个局限：

1. 减少人工构建和维护文化负载词词表的工作。
2. 支持更多语言、文化背景以及快速变化的网络梗和俚语。

Mem0 用于保存和复用已经获得的翻译知识；Tavily 用于在记忆中找不到相关知识时进行在线检索。经过整理的 Web 知识会写回 Mem0，使后续相同或相似表达可以直接复用，从而减少搜索成本和响应时间。

## 2. 核心设计原则

### 2.1 Mem0 的检索输入只使用被检测表达式

Detector 输出文化负载表达式 `span_i` 后，Mem0 的检索 query 只使用该表达式，而不拼接完整源句：

```text
memory_query = detected_expression
```

原因是现有 embedding 模型的训练目标是让 detector 找到的表达形式与知识库中的规范表达互相匹配。若将完整句子、目标语言或其他说明一起编码，会改变 embedding 的输入分布，并可能稀释表达式本身的语义。

完整源句仍然会用于：

- Tavily 搜索查询构造；
- 基于候选含义生成翻译；
- 候选翻译仲裁。

### 2.2 检索端和写入端保持一致

Mem0 中每条知识的向量索引字段应当是规范化的 `expression`，而不是整段 JSON 或完整知识描述：

```text
vector = custom_embedder.encode(knowledge.expression)
```

完整的结构化知识作为 metadata 或 payload 保存。这样可保持以下训练和检索关系：

```text
Detector 输出的表达变体  <──向量相似度──>  规范 expression
```

`aliases` 初期只作为元数据保存，不单独进入索引。后续可以通过消融实验判断是否需要为 alias 建立额外索引记录，并让它们指向相同的 `knowledge_id`。

### 2.3 不设置独立的 Context Verifier

Mem0 返回的每个候选含义分别交给 Translator 生成一个候选翻译，再由 Arbitration 根据完整源句选择最合适的结果。上下文语义消歧由“逐义翻译 + 候选仲裁”完成，不再额外调用一次 verifier。

### 2.4 Tavily 只在 Memory Miss 时调用

当前版本采用严格的缓存优先策略：

- Memory Hit：直接使用 Mem0 返回的候选知识，不调用 Tavily。
- Memory Miss：调用 Tavily，综合 Web 证据，生成结构化知识并写回 Mem0。

“向量检索命中是否等价于获得可用知识”暂不在当前版本中进一步拆分。后续可再研究相似度阈值、知识质量判断和知识过期机制。

### 2.5 记忆保存双语翻译知识

知识记录同时保存源语含义、目标语推荐表达和翻译指导：

```json
{
  "target_lang": "zh",
  "target_equivalents": ["完蛋了", "陷入严重困境"],
  "translation_guidance": "按上下文表达处境糟糕，不保留烹饪意象。"
}
```

目标语建议不是要求逐字套用，而是约束 Translator 正确呈现义项并避免源语意象的生硬直译。只有目标语言
存在自然、惯用的对应表达时，才允许保留源习语的字面意象。由于知识与目标语相关，Mem0 使用
`source_lang + target_lang` namespace 隔离记录。

## 3. 完整系统流程

```text
                         Source sentence x
                                  │
                                  ▼
                    DeReA-style Detector
                                  │
                   detected span_i + reasoning
                                  │
                 ┌────────────────┴────────────────┐
                 │                                 │
           no cultural span                  cultural span
                 │                                 │
                 ▼                                 ▼
          direct_8B fallback          Mem0 Search(span_i only)
                                                   │
                              ┌────────────────────┴────────────────────┐
                              │                                         │
                         Memory Hit                                Memory Miss
                              │                                         │
                    Top-K candidate senses                        Tavily Search
                              │                  (span + source context + target language)
                              │                                         │
                              │                                  Web Evidence
                              │                                         │
                              │                              Knowledge Synthesis
                              │                                         │
                              │                              Schema Validation
                              │                                         │
                              │                               Write into Mem0
                              │                                         │
                              └────────────────────┬────────────────────┘
                                                   │
                                      Translation Knowledge
                                                   │
                              one sense per Translator call
                                                   │
                       direct_8B plus c1, c2, ..., ck translations
                                                   │
                                                   ▼
                                              Arbitration
                                                   │
                                                   ▼
                                          Final Translation
```

`c0` 仍生成并保存，但不进入仲裁；顶层 `direct_8B` 与合格知识候选一起进入正常仲裁。没有合格知识候选
或仲裁失败时直接回退到 `direct_8B`。

## 4. 各模块职责

### 4.1 Detector

输入：

- 完整源句 `x`；
- 源语言信息。

输出：

- 检测到的文化负载表达式 `span_i`；
- 可选的检测 reasoning；
- 未检测到表达式时的空结果。

Detector 的输出表达式必须尽量保留原文形式，因为它将直接作为自定义 embedding 模型的输入。

### 4.2 Custom Embedder

使用项目中已经训练好的 embedding 模型替换 Mem0 默认 embedding。逻辑接口可抽象为：

```python
class CustomEmbedder:
    def embed(self, text: str) -> list[float]:
        return model.encode(text)
```

需要保证：

- 查询时仅编码 detector 找到的表达式；
- 写入时仅编码知识记录的 `expression`；
- 模型的 pooling、归一化和预处理方式与训练阶段一致；
- 向量数据库的维度与模型输出维度一致；
- 更换 embedding 模型或维度时，新建或重建 collection，不能复用旧向量索引。

标准 Mem0 搜索接口通常接收文本 query，并由配置的 embedder 在内部产生向量。若直接向底层向量库传入预计算向量，则需要单独封装检索适配器，而不能假定 `Memory.search()` 接受向量。

### 4.3 Knowledge Memory（Mem0）

Mem0 保存已经验证并结构化的文化知识。检索过程为：

1. 接收 `span_i`。
2. 使用自定义 embedder 生成 query vector。
3. 从 expression 向量索引中取 Top-K。
4. 按 `knowledge_id` 去重。
5. 返回完整的结构化知识 payload。

记忆 namespace 同时包含源语言和目标语言，防止中文推荐译法被日文等其他目标语任务误用。

对于一词多义，应将每个 sense 保存成独立记录，而不是把多个含义合并到同一条记录。这样 Translator 可以真正做到一次只使用一个候选含义。

### 4.4 Tavily Search

仅在 Memory Miss 时触发。与 Mem0 不同，Web 查询应该使用表达式和完整上下文，以提高消歧及检索质量：

```text
expression + source sentence + source language + target language + detector reasoning
```

Tavily 返回的是 Web evidence，不应直接作为最终记忆写入。Prompt 可以要求结构化输出，但仍需由 Knowledge Synthesis 和 Schema Validation 负责归纳、清洗与校验。

运行时允许配置多个 Tavily Key。每次 Memory Miss 以轮询方式选择起始 Key；若当前 Key 因额度耗尽、
鉴权失败或账号禁止访问而被拒绝，则同一次搜索继续尝试其余 Key，并将失败 Key 临时冷却。每个搜索
请求维护自己的候选 Key 顺序，因此并发失败重试也不会因共享轮询游标而漏试某些 Key。该机制只改变
Web evidence 的获取方式，不改变缓存优先、知识合成、schema 校验和失败时回退 Direct Translation 的边界。

### 4.5 Knowledge Synthesis

该模块从 Web evidence 中生成一个或多个独立的 TranslationKnowledge 记录，主要任务包括：

- 提炼表达式在源语言下的真实含义；
- 区分俚语、习语、典故、网络梗等类型；
- 补充语体和必要的文化背景；
- 保留证据来源及检索时间；
- 生成一个或多个自然的目标语推荐表达；
- 明确是否应丢弃源语的字面意象；
- 多义项拆分为多条记录。

### 4.6 Schema Validation

写入 Mem0 前至少检查：

- 必需字段是否存在；
- `expression`、`source_lang` 和 `target_lang` 是否与任务一致；
- `sense` 是否非空且不是目标语言译文；
- `confidence` 是否在 `[0, 1]`；
- evidence 是否包含可追溯 URL；
- 日期与 schema version 是否有效；
- `target_equivalents` 是否至少包含一个非空的自然目标语表达；
- `translation_guidance` 是否非空；
- 多义项是否已经拆分。

若 Tavily 或知识合成失败，不写入低质量记忆，系统回退到顶层 `direct_8B`。

### 4.7 Translator

Translator 始终先产生一个无外部知识的完整句子翻译 `c0`。对于每条候选知识，再基于“完整源句 +
单条候选知识”独立调用 Translator；`c0` 只在程序侧用于宽松的完整性检查，不会出现在知识翻译提示词中：

```text
c0 = translate(source_sentence)
c1 = translate(source_sentence, knowledge=knowledge_1)
c2 = translate(source_sentence, knowledge=knowledge_2)
...
ck = translate(source_sentence, knowledge=knowledge_k)
```

Translator 的运行时模型由 base model 和可选的语言方向 adapter 组成。`c0` 始终由 base model 生成；
当启用 adapter 模式时，只有携带检索知识的 `c1...ck` 会按 `(source_lang, target_lang)` 路由到对应
adapter。路由优先匹配完整语言标签（如 `en-GB → zh-CN`），再匹配基础语言标签（`en → zh`）；没有
匹配 adapter 时自动回退 base model。因此未检测到表达、没有得到有效知识或当前翻译方向没有 LoRA
都不会调用 adapter。Detector、Knowledge Synthesizer 和 Arbitrator 不参与该路由，继续使用 base model。

CLI 通过 `--translator-mode base|adapter` 控制是否启用路由，并通过可重复的
`--translation-adapter SOURCE:TARGET=MODEL` 注册未来的多个翻译方向。这里的 `MODEL` 是
OpenAI-compatible 服务暴露的 adapter 模型名，而不是本地路径；本地 LoRA 路径在启动 vLLM 时通过
`--lora-modules MODEL=PATH` 注册。

CLI 在样本级使用线程池并发执行，默认 `--workers 4`。单条样本内部仍保持 Detector → Mem/Web →
Translator → Arbitration 的依赖顺序，不同样本之间则可以同时等待 Web 和模型服务，使 vLLM 利用连续
批处理提高吞吐。主线程按原始输入顺序汇总结果，并按 `--checkpoint-interval` 原子保存有序前缀；进度条
显示已用时间、预计剩余时间和每秒处理量。可用 `--workers 1` 做严格串行对照实验。

不能一次把所有候选 sense 同时交给 Translator，否则模型可能混合多个含义，导致后续无法判断是哪条知识产生了该译文。
Detector 与外部知识都属于可能出错的上游证据，而不是强制约束。Translator 必须先根据完整源句判断
detected expression、sense、`target_equivalents`、translation guidance、register 与 cultural note 是否
与语境一致：一致时利用，冲突时忽略。各字段内部自洽不能替代与源句的一致性检查。

目标语等价表达只用于翻译完整句子中的表达式跨度，不能作为独立答案。生成后检查目标语言和句子覆盖度；
若输出只是习语短语、严重缩短或仍以源语言为主，则把具体问题反馈给模型定向重写。达到重试上限仍
不合格的候选被丢弃；若没有其他合格知识候选，最终回退到 `direct_8B`。

### 4.8 Arbitration

Arbitration 使用完整源句比较顶层 `direct_8B` 与所有合格的知识候选 `c1...ck`。`c0` 不进入仲裁。
输入仅包含：

- 源句；
- 被检测表达式；
- Detector reasoning（仅作为可能出错的辅助证据）；
- 源语言与目标语言；
- 请求内临时候选编号；
- 每个候选的翻译文本。
- 知识候选对应的 sense、目标语等价表达、translation guidance、register 与 cultural note；无知识候选标记为
  `knowledge=null`。

内部编号 `direct_8B, c1...ck` 在调用仲裁模型前统一映射为 `candidate_1...candidate_n`，选中后再映射
回内部编号，因此仲裁模型看不到候选的特殊身份。候选来源、生成模型、knowledge ID 和评测参考译文均不提供，
避免来源偏置与 reference leakage；但会提供判断 contextual sense 所需的语义知识。仲裁把所有知识和 Detector
reasoning 都视作可错的证据，严格先检查每个候选依据的 sense 是否符合完整源句；错误 sense、属于其他表达式的
知识、信息缺失、增译、目标语言错误和仅含习语释义的候选会被淘汰。`knowledge=null` 不构成减分，模型直接依据
源句检查该候选。第二步只在 sense 与源句成立的候选中比较文化含义、语体、流畅度、自然度与语境适切性。
仲裁只返回一个临时候选编号，最终译文由程序原样
复制，不能改写、润色或融合；映射回内部编号后可以正常选择 `direct_8B`。若没有合格知识候选，或者仲裁
调用失败，流水线回退到 `direct_8B`。

仲裁模型只需输出选择与理由：

```json
{
  "selected_candidate_id": "candidate_2",
  "reason": "该候选与源句中的讽刺和非正式语境最一致"
}
```

模型实际看到并返回临时编号；程序将其映射回 `direct_8B` 或 `c1...ck`，随后从对应候选原样填充
`final_translation`。
仲裁标准包括语义忠实度、文化含义、上下文适配、目标语言自然度和语体一致性。最终进入 COMET 等翻译
指标评分的字段必须是 `final_translation`。

## 5. TranslationKnowledge Schema

建议的初始结构如下：

```json
{
  "knowledge_id": "tk_en_cooked_001",
  "expression": "cooked",
  "aliases": ["we're cooked"],
  "sense": "doomed, defeated, or in serious trouble",
  "type": "slang",
  "source_lang": "en",
  "definition_lang": "en",
  "target_lang": "zh",
  "target_equivalents": ["完蛋了", "陷入严重困境"],
  "translation_guidance": "根据上下文表达已经没有希望或陷入严重困境，不保留烹饪意象。",
  "register": "informal",
  "cultural_note": "Used to describe a situation that is beyond recovery or likely to end badly.",
  "example": "If the teacher checks our homework, we're cooked.",
  "confidence": 0.91,
  "last_verified": "2026-08-17",
  "evidence": [
    {
      "url": "https://example.com/source",
      "title": "Evidence title",
      "retrieved_at": "2026-08-17"
    }
  ],
  "schema_version": "1.1"
}
```

字段说明：

| 字段 | 用途 |
| --- | --- |
| `knowledge_id` | 唯一标识一条具体义项 |
| `expression` | 规范表达式，也是主要向量索引文本 |
| `aliases` | 表达变体，初期仅作为元数据 |
| `sense` | 源语言下的含义解释 |
| `type` | slang、idiom、meme、allusion 等类型 |
| `source_lang` | 表达式所属语言 |
| `definition_lang` | 含义解释所使用的语言 |
| `target_lang` | 推荐译法所属的目标语言，也是记忆隔离键的一部分 |
| `target_equivalents` | 该义项在目标语言中的自然推荐表达 |
| `translation_guidance` | 上下文翻译策略及是否保留源语意象的约束 |
| `register` | 正式、非正式、冒犯性等语体信息 |
| `cultural_note` | 翻译所需的文化背景 |
| `example` | 典型源语言用例 |
| `confidence` | 综合证据后的知识置信度 |
| `last_verified` | 最近验证日期 |
| `evidence` | 可追溯的 Web 证据 |
| `schema_version` | 便于以后迁移和兼容 |

## 6. 路由与执行伪代码

```python
def translate_with_online_memory(source_sentence, source_lang, target_lang, direct_8b):
    detection = detector.detect(source_sentence, source_lang)

    direct_candidate = translator.translate(
        source_sentence=source_sentence,
        target_lang=target_lang,
        knowledge=None,
    )

    if not detection.has_cultural_span:
        return direct_8b

    expression = detection.span

    # Mem0 query 中只能放 detector 找到的表达式。
    memories = memory.search(
        query=expression,
        source_lang=source_lang,
        target_lang=target_lang,
        top_k=TOP_K,
    )
    knowledge_items = deduplicate_by_knowledge_id(memories)

    if not knowledge_items:  # Memory Miss
        web_evidence = tavily.search(
            expression=expression,
            source_sentence=source_sentence,
            source_lang=source_lang,
            target_lang=target_lang,
            detector_reasoning=detection.reasoning,
        )

        knowledge_items = knowledge_synthesizer.synthesize(
            expression=expression,
            source_lang=source_lang,
            target_lang=target_lang,
            evidence=web_evidence,
        )
        knowledge_items = schema_validator.filter_valid(knowledge_items)

        for knowledge in knowledge_items:
            # expression 建立向量索引，完整 schema 保存为 payload。
            memory.add(
                index_text=knowledge.expression,
                payload=knowledge,
            )

    candidates = [
        {
            "candidate_id": "c0",
            "knowledge_id": None,
            "sense": None,
            "translation": direct_candidate,
        }
    ]

    for index, knowledge in enumerate(knowledge_items, start=1):
        translation = translator.translate(
            source_sentence=source_sentence,
            target_lang=target_lang,
            knowledge=knowledge,
        )
        candidates.append(
            {
                "candidate_id": f"c{index}",
                "knowledge_id": knowledge.knowledge_id,
                "sense": knowledge.sense,
                "translation": translation,
            }
        )

    arbitration_candidates = [
        # candidates[0],  # c0 仅保存，不进入仲裁。
        {
            "candidate_id": "direct_8B",
            "translation": direct_8b,
        },
        *candidates[1:],
    ]

    if len(arbitration_candidates) == 1:
        return direct_8b

    decision = arbitrator.select(
        source_sentence=source_sentence,
        expression=expression,
        source_lang=source_lang,
        target_lang=target_lang,
        candidates=arbitration_candidates,
    )
    return decision.final_translation
```

Web 搜索得到的新知识在当前请求中可直接用于翻译，不需要写入 Mem0 后再搜索一次。

## 7. 关键边界情况

### 7.1 Detector 未找到文化负载词

直接返回 `direct_8B`，不访问 Mem0 和 Tavily。

### 7.2 Mem0 返回多个相似表达式或多个义项

按 `knowledge_id` 去重，每个 sense 独立生成译文，最终交给 Arbitration。当前阶段不增加独立 verifier。

### 7.3 Mem0 未命中且 Tavily 失败

返回 `direct_8B`，记录失败原因，但不写入空白或低质量知识。

### 7.4 Web 结果包含互相冲突的解释

Knowledge Synthesis 应保留证据充分的独立义项并降低不确定知识的 confidence。无法满足 schema 和证据要求的记录不写入 Mem0。

### 7.5 同一句包含多个文化负载表达式

对每个 `span_i` 分别检索知识。组合候选数量需要设上限，避免各表达式义项做无界笛卡尔积。实现初期可以优先处理 detector 置信度最高的表达式，之后再扩展为受限 beam search。

## 8. 日志与可复现实验

每个样本建议记录：

- detector 输出、reasoning 和置信度；
- Mem0 query、Top-K 结果、分数及命中/未命中路由；
- Tavily query、证据 URL、搜索成本与延迟；
- 合成后知识、schema 校验结果和 Mem0 写入记录；
- 每个 sense 对应的候选翻译；
- Arbitration 选择结果及原因；
- 最终翻译；
- embedding 模型版本、memory collection 版本和 prompt 版本。

建议分别报告三种设置，避免在线写入导致测试顺序泄漏：

1. **Frozen Memory**：固定记忆快照，只读，不在测试中写入。
2. **Cold Start**：从空记忆开始，观察首次搜索成本与知识积累过程。
3. **Online Memory**：允许边测试边写入，但必须固定样本顺序并保存最终快照。

除了 COMET，还应评估：

- 文化负载词检测准确率；
- Memory Hit Rate；
- 知识检索 Recall@K；
- 最终义项选择准确率；
- Web 调用率；
- 平均延迟和搜索/API 成本；
- 写入记忆的知识质量；
- 不同目标语言上的迁移能力。

## 9. 当前版本明确保留的问题

以下内容暂不纳入第一版实现，后续通过实验决定：

- Memory Hit 与 Knowledge Hit 的进一步区分；
- 命中记忆后的 Web 复核或定期刷新；
- 基于 `last_verified` 的自动过期策略；
- aliases 是否应分别建立向量索引；
- Top-K、相似度阈值和 confidence 阈值的最优设置；
- Mem0 混合检索分数与纯向量相似度的对比；
- 多文化负载表达式的组合搜索策略。

## 10. 最终框架总结

本框架的核心链路为：

```text
Detector 检测表达式
    → 仅用表达式查询 Mem0
    → 命中时逐义生成候选翻译
    → 未命中时使用上下文调用 Tavily
    → 综合并验证 Web 知识
    → 以 expression 建索引、完整 schema 写入 Mem0
    → 每条 sense 独立生成翻译
    → 以 direct_8B 替换 c0，与 c1...ck 一起映射为临时匿名编号并进行忠实度优先的 Arbitration
    → 无合格知识候选或仲裁失败时回退到 direct_8B
    → 输出 final_translation
```

它保留了 DeReA 的检测、候选翻译和仲裁思想，同时利用在线搜索扩充文化知识，再通过记忆复用降低重复 Web 检索成本。
