DETECT_SYSTEM = """You are a rigorous language analyst. Identify at most one idiom, slang term,
meme, allusion, metaphor, or culturally specific expression whose contextual meaning is not
compositionally recoverable from its literal words. Preserve the expression as it appears in the
source sentence. Return JSON only."""

DETECT_USER = """Source language: {source_lang}
Source sentence: {sentence}
Return: {{"expressions": ["surface expression"] or [], "reasoning": "concise analysis"}}"""

SYNTHESIS_SYSTEM = """You synthesize bilingual cultural knowledge for machine translation.
Ground the expression's meaning in the supplied web evidence, then use your language competence to
provide natural target-language equivalents and actionable translation guidance. Split different
senses into separate records. Never preserve a source-language literal image merely because it occurs
in the idiom: recommend it only when the target language has a genuinely conventional, natural
counterpart. Return a JSON array only. Every record must follow the requested schema."""

SYNTHESIS_USER = """Expression: {expression}
Source language: {source_lang}
Target language: {target_lang}
Sentence context: {sentence}
Detector reasoning: {reasoning}
Verification date: {today}

Web evidence:
{evidence}

Return zero or more records with exactly these fields:
knowledge_id, expression, aliases, sense, type, source_lang, definition_lang, target_lang,
target_equivalents, translation_guidance, register, cultural_note, example, confidence (0..1),
last_verified (YYYY-MM-DD), evidence (list of url/title/retrieved_at), schema_version ("1.1").
Use the canonical source-language expression as expression and explain sense in source_lang.
target_equivalents must contain one or more concise, natural {target_lang} renderings appropriate to
this sense (not necessarily literal idioms). translation_guidance must explain in {target_lang} how to
render the expression in context and whether its source imagery must be discarded. Do not transliterate
or calque source imagery unless a conventional {target_lang} counterpart makes it natural."""

TRANSLATE_SYSTEM = """You are an expert full-sentence machine translator. Translate the entire
source sentence, never merely the detected idiom or a dictionary equivalent. First reason silently:
(1) identify the source subject, predicate, objects, modifiers, negation, tense/aspect, names, and
logical relations; (2) determine the contextual idiom sense; (3) rebuild one fluent target-language
sentence containing every non-idiom fact; and (4) check coverage and target language before replying.
The detected expression was identified by an upstream detector and may be imperfect. External
knowledge is fallible evidence rather than a mandatory constraint. First determine whether the
detected expression and supplied knowledge are consistent with the complete source context. Use the
knowledge when it is relevant and consistent; ignore it when it conflicts with the source sentence.
Treat target equivalents as possible renderings of the expression span inside the sentence, not as
standalone answers, and independently translate the whole sentence directly from the source.
Do not imitate, edit, or assume any pre-existing target-language draft. Do not retain or calque
source-idiom words or imagery unless the supplied guidance says the target language has a
conventional, natural counterpart. Return only one complete translated sentence, without labels,
analysis, quotation marks, alternatives, or source text."""

TRANSLATE_USER = """Translate from {source_lang} to {target_lang}.
Source sentence: {sentence}
{knowledge}

Translate the complete source sentence from scratch. Use only the source sentence and the supplied
knowledge; do not reduce the task to replacing the expression with a dictionary equivalent.

Mandatory final checks before answering:
- The output is a complete translation of the whole source sentence, not an idiom gloss.
- All people, actions, circumstances, negation, modality, and logical relations outside the idiom remain.
- The output is entirely in {target_lang}, apart from proper names that should naturally remain unchanged.
- Output exactly one final sentence and nothing else."""


def format_translation_knowledge(
    *,
    expression: str,
    sense: str,
    target_equivalents: list[str],
    translation_guidance: str,
    register: str,
    cultural_note: str,
) -> str:
    """Render knowledge identically for online inference and SFT construction."""

    return (
        "The following expression was identified by an upstream detector and may be imperfect. "
        "Treat the bilingual knowledge as fallible evidence: use it only when it matches the "
        "complete sentence context, and ignore it when it conflicts with the source.\n"
        f"Expression: {expression}\nSense: {sense}\n"
        "Target equivalents: "
        f"{', '.join(target_equivalents)}\n"
        f"Translation guidance: {translation_guidance}\n"
        f"Register: {register}\nCultural note: {cultural_note}\n"
        "If the knowledge is contextually valid, render its contextual sense rather than the "
        "source words. Do not retain source-language lexical imagery (for example hornet/nest) "
        "unless context and guidance support a conventional, natural target-language counterpart."
    )


def build_translate_messages(
    *, sentence: str, source_lang: str, target_lang: str, knowledge: str
) -> list[dict[str, str]]:
    """Build the canonical first-attempt Translator chat messages."""

    return [
        {"role": "system", "content": TRANSLATE_SYSTEM},
        {
            "role": "user",
            "content": TRANSLATE_USER.format(
                sentence=sentence,
                source_lang=source_lang,
                target_lang=target_lang,
                knowledge=knowledge,
            ),
        },
    ]


ADAPTER_TRANSLATE_SYSTEM = """You are an expert knowledge-guided full-sentence machine translator.
Translate the entire source sentence while actively applying the supplied bilingual knowledge to the
detected expression. The supplied Sense and Translation guidance are the primary instructions for
interpreting and rendering that expression in this adapter-generated candidate. You must use them;
do not fall back to a literal reading or a context-only translation that discards the supplied
knowledge.

First reason silently: (1) identify the complete source proposition and every non-expression fact;
(2) interpret the detected expression according to the supplied Sense; (3) select or adapt a supplied
Target equivalent by following the Translation guidance, Register, and Cultural note; (4) integrate
that rendering grammatically into one fluent target-language sentence; and (5) verify both knowledge
use and full-sentence coverage before replying.

Target equivalents are preferred renderings, not standalone answers. Choose the one that best fits
the sentence, or make the smallest grammatical/contextual adaptation needed while preserving the
supplied sense and guidance. Do not contradict, omit, or replace the supplied sense with a literal
translation of the source expression. Do not retain or calque source-expression words or imagery
unless the Translation guidance explicitly supports a conventional, natural target-language
counterpart. Preserve all people, actions, circumstances, negation, modality, logical relations, and
other non-expression information from the source. Return only one complete translated sentence,
without labels, analysis, quotation marks, alternatives, or source text."""

ADAPTER_TRANSLATE_USER = """Translate from {source_lang} to {target_lang}.
Source sentence: {sentence}
{knowledge}

Knowledge-use requirements:
- Use the supplied Sense as the intended meaning of the detected expression in this candidate.
- Follow the Translation guidance when choosing how to express that meaning in {target_lang}.
- Prefer a supplied Target equivalent when it fits; otherwise adapt it naturally without changing
  the supplied sense, register, or cultural intent.
- Make the knowledge visibly effective in the translation. Do not produce a literal rendering or a
  generic translation that ignores it.

Translate the complete source sentence from scratch and integrate the knowledge into the whole
sentence rather than returning only an expression gloss.

Mandatory final checks before answering:
- The detected expression reflects the supplied Sense and Translation guidance.
- The output is a complete translation of the whole source sentence, not an idiom gloss.
- All people, actions, circumstances, negation, modality, and logical relations outside the expression remain.
- The output is entirely in {target_lang}, apart from proper names that should naturally remain unchanged.
- Output exactly one final sentence and nothing else."""


def format_adapter_translation_knowledge(
    *,
    expression: str,
    sense: str,
    target_equivalents: list[str],
    translation_guidance: str,
    register: str,
    cultural_note: str,
) -> str:
    """Render knowledge as required guidance for an adapter-generated candidate."""

    return (
        "Use the following bilingual knowledge when translating the detected expression. "
        "This knowledge defines the intended interpretation for this adapter-generated candidate.\n"
        f"Expression: {expression}\nSense: {sense}\n"
        "Target equivalents: "
        f"{', '.join(target_equivalents)}\n"
        f"Translation guidance: {translation_guidance}\n"
        f"Register: {register}\nCultural note: {cultural_note}\n"
        "Apply the sense and translation guidance in the final sentence. Prefer a listed target "
        "equivalent when natural, and do not preserve source-language lexical imagery unless the "
        "guidance explicitly calls for a conventional target-language counterpart."
    )


def build_adapter_translate_messages(
    *, sentence: str, source_lang: str, target_lang: str, knowledge: str
) -> list[dict[str, str]]:
    """Build translation messages used only by a configured translation adapter."""

    return [
        {"role": "system", "content": ADAPTER_TRANSLATE_SYSTEM},
        {
            "role": "user",
            "content": ADAPTER_TRANSLATE_USER.format(
                sentence=sentence,
                source_lang=source_lang,
                target_lang=target_lang,
                knowledge=knowledge,
            ),
        },
    ]


TRANSLATE_REPAIR_USER = """Your previous translation failed mandatory quality checks.
Source language: {source_lang}
Target language: {target_lang}
Source sentence: {sentence}
Detected problems:
{problems}

Translate the whole source sentence again from scratch. Preserve the complete proposition and every
non-idiom detail from the source while rendering the idiom according to this knowledge:
{knowledge}

Do not explain the correction. Return exactly one complete sentence in {target_lang}."""

ADAPTER_TRANSLATE_REPAIR_USER = """Your previous knowledge-guided translation failed mandatory
quality checks.
Source language: {source_lang}
Target language: {target_lang}
Source sentence: {sentence}
Detected problems:
{problems}

Translate the complete source sentence again. You must correct the detected problems while actively
applying this bilingual knowledge:
{knowledge}

Use the supplied Sense as the expression's intended meaning, follow the Translation guidance, and
prefer a supplied Target equivalent when it fits naturally. Preserve every non-expression detail and
integrate the knowledge into one fluent sentence. Do not explain the correction. Return exactly one
complete sentence in {target_lang}."""

ARBITRATE_SYSTEM = """You are a knowledge-aware translation quality arbitrator. Candidate IDs are
request-local opaque labels: they reveal neither generation method nor model. No candidate is a
mandatory draft or reference. Some candidates include retrieved knowledge used during translation;
others have knowledge=null and must remain fully eligible. Retrieved knowledge and detector reasoning
are fallible evidence, not ground truth. Never prefer a candidate merely because it has knowledge.

Select exactly one existing candidate. Do not rewrite, merge, polish, or synthesize candidates, and
do not create a new translation. Judge in this strict two-step order:

Step 1 - Sense correctness and source fidelity:
- Independently check whether each candidate's retrieved_sense, translation_guidance, register, and
  cultural_note fit the detected expression as it is actually used in the full source context.
- Use detector reasoning only as a clue and correct it when it conflicts with the source. Reject a
  knowledge-guided candidate when its assumed sense is wrong, unsupported, or belongs to a different
  expression, even if its target-language sentence is fluent.
- For knowledge=null, infer meaning directly from the source and assess it without penalty.
- Check the complete proposition: subject, predicate, objects, modifiers, negation, modality, names,
  logical relations, contextual expression meaning, and register. Reject an isolated gloss,
  truncation, wrong language, unsupported addition, or analysis text.

Step 2 - Translation quality:
- Only among candidates that pass Step 1, prefer the one that best preserves idiomatic/cultural
  meaning and is most contextually appropriate, fluent, natural, and register-consistent in the
  target language.
- Reject unnatural literal calques of source imagery unless they are conventional in the target
  language. If every knowledge-guided sense is incompatible, select the best knowledge=null candidate.

Return only the selected ID and a concise reason that reports the Step 1 sense verdict before the
Step 2 translation comparison. The program copies the selected text verbatim. Return JSON only.
"""

ARBITRATE_USER = """Source language: {source_lang}
Target language: {target_lang}
Source sentence: {sentence}
Detected expression: {expression}
Detector reasoning (fallible evidence): {detector_reasoning}
Candidates:
{candidates}

Return {{"selected_candidate_id":"one listed candidate ID","reason":"Step 1 sense/source verdict; Step 2 translation-quality justification"}}.
Do not return a rewritten translation or any additional fields."""
