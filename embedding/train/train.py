import os
from types import MethodType

import torch
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import BatchSamplers
from datasets import load_from_disk


class ZeRO3SentenceTransformerTrainer(SentenceTransformerTrainer):
    """Make SentenceTransformer saving consume DeepSpeed's gathered state dict.

    sentence-transformers 5.7 ignores the state dict gathered by Transformers
    and asks the ZeRO-3-sharded model to save itself again. Only rank 0 enters
    that second gather, which causes a collective-operation deadlock.
    """

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        if state_dict is None:
            return super()._save(output_dir, state_dict=state_dict)

        transformer_module = self.model[0]
        transformer_model = transformer_module.model

        # SentenceTransformer registers the HF model below module ``0.model``.
        # Account for wrappers that may prefix the complete model.
        prefixes = (
            "0.model.",
            "module.0.model.",
            "model.0.model.",
            "_orig_mod.0.model.",
        )
        prefix = max(prefixes, key=lambda item: sum(key.startswith(item) for key in state_dict))
        transformer_state_dict = {
            key[len(prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        if not transformer_state_dict:
            sample_keys = list(state_dict)[:5]
            raise RuntimeError(
                "无法从 DeepSpeed state_dict 中找到 SentenceTransformer 的 Transformer 权重。"
                f" state_dict 示例键: {sample_keys}"
            )

        original_save = transformer_module.save

        def save_with_consolidated_weights(module, path, *args, safe_serialization=True, **kwargs):
            os.makedirs(path, exist_ok=True)
            transformer_model.save_pretrained(
                path,
                state_dict=transformer_state_dict,
                safe_serialization=safe_serialization,
            )
            module.processor.save_pretrained(path)
            module.save_config(path)

        transformer_module.save = MethodType(save_with_consolidated_weights, transformer_module)
        try:
            # Keep the directly loadable SentenceTransformer directory layout
            # without gathering the still-sharded live parameters again.
            self.model.save_pretrained(
                output_dir,
                # Model-card generation may inspect/run the live model. Under
                # ZeRO-3 this method is executed only on rank 0, so touching a
                # sharded parameter here starts a rank-0-only all-gather while
                # the other ranks have moved to checkpoint collectives.
                create_model_card=False,
                safe_serialization=getattr(self.args, "save_safetensors", True),
            )
            torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
        finally:
            transformer_module.save = original_save

MODEL_NAME = "../../model/base/Qwen3-Embedding-8B/"  
DATA_PATH = "./processed_dataset"
OUTPUT_DIR = "../../model/qwen3-8b-Embedding-finetuned-new"

print("正在加载数据集...")
dataset = load_from_disk(DATA_PATH)
train_dataset = dataset["train"]
eval_dataset = dataset["test"]

print(f"正在加载模型: {MODEL_NAME}...")
model = SentenceTransformer(
    MODEL_NAME,
    trust_remote_code=True,
    model_kwargs={"torch_dtype": torch.bfloat16},
)

model[0].auto_model.gradient_checkpointing_enable()
model[0].auto_model.config.use_cache = False


loss = MultipleNegativesRankingLoss(model=model, gather_across_devices=True)


args = SentenceTransformerTrainingArguments(
    output_dir=OUTPUT_DIR,
    logging_steps=50,
    save_strategy="epoch",
    eval_strategy="steps",
    eval_steps=200,
    save_total_limit=2,           
    
    num_train_epochs=3,           
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    learning_rate=2e-5,
    warmup_steps=0.1,
    
    fp16=False,
    bf16=True,
    gradient_accumulation_steps=16,
    gradient_checkpointing=True,
    deepspeed="./ds_zero3.json",

    batch_sampler=BatchSamplers.NO_DUPLICATES,
    
    run_name="qwen3-8b-slang-finetune",
)


trainer = ZeRO3SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    loss=loss,
)

print("开始训练...")
trainer.train()


print(f"训练完成，正在保存模型到 {OUTPUT_DIR}/final")
trainer.save_model(f"{OUTPUT_DIR}/final")

# Keep every rank alive until rank 0 has finished writing the final shards.
if torch.distributed.is_available() and torch.distributed.is_initialized():
    torch.distributed.barrier()
