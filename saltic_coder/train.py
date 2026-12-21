"""Дообучение маленькой модели на Saltic (ZEP-151): Unsloth, QLoRA, бенч до и после, GGUF.

Работает на Kaggle с видеокартой (saltic_coder/kaggle_train.py ставит зависимости и зовёт его):

    python -m saltic_coder.train --data data --out out --compiler <saltic>/bootstrap/saltic --saltic-home <saltic>

Рецепт — из руководства Unsloth по Gemma 4 (unsloth.ai/docs/models/gemma-4/train): FastModel,
шаблон чата gemma-4 без размышлений, loss только по ответам, экспорт save_pretrained_gguf.
Чекпоинт — каждые --save-steps шагов в OUT/checkpoints: оборванный прогон продолжается с него.
"""

# isort: split
# Unsloth — первым: он правит transformers и trl при импорте, иначе обучение без его ускорений.
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only

# isort: split
import argparse
import json
import shutil
from pathlib import Path

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

from saltic_coder.bench import run as bench

USER_TURN, MODEL_TURN = "<|turn>user\n", "<|turn>model\n"  # разметка шаблона gemma-4


def make_generate(model, tokenizer, temperature=0.7, max_new_tokens=1024):
    """generate(prompt, n) для бенча: n ответов модели на одну задачу."""

    def generate(prompt, n):
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to("cuda")
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            top_k=64,
            num_return_sequences=n,
            use_cache=True,  # без кэша у E2B мусорные логиты (руководство Unsloth)
        )
        return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    return generate


def dataset(tokenizer, data):
    """train/eval из collect.py → текст в шаблоне чата."""
    ds = load_dataset(
        "json", data_files={"train": str(data / "train.jsonl"), "eval": str(data / "eval.jsonl")}
    )

    def to_text(batch):
        return {
            "text": [
                tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False).removeprefix(
                    "<bos>"
                )
                for m in batch["messages"]
            ]
        }

    return ds.map(to_text, batched=True, remove_columns=ds["train"].column_names)


def train(model, tokenizer, ds, a):
    ckpt = a.out / "checkpoints"
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        args=SFTConfig(
            dataset_text_field="text",
            max_length=a.max_seq,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=a.epochs,
            learning_rate=a.lr,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.001,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=a.save_steps,
            save_strategy="steps",
            save_steps=a.save_steps,
            save_total_limit=2,
            output_dir=str(ckpt),
            seed=3407,
            report_to="none",
        ),
    )
    # учим только ответы: задача и контекст файла в loss не идут
    trainer = train_on_responses_only(trainer, instruction_part=USER_TURN, response_part=MODEL_TURN)
    return trainer.train(resume_from_checkpoint=any(ckpt.glob("checkpoint-*")))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--saltic-home", type=Path)
    ap.add_argument("--model", default="unsloth/gemma-4-E2B-it")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--full-precision", action="store_true", help="LoRA вместо QLoRA (на T4 16 ГБ влезает)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--bench-n", type=int, default=4)
    ap.add_argument("--quant", default="q4_k_m")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    judge = {"saltic_home": a.saltic_home, "n": a.bench_n, "k": a.bench_n}

    model, tokenizer = FastModel.from_pretrained(
        model_name=a.model, dtype=None, max_seq_length=a.max_seq, load_in_4bit=not a.full_precision
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")  # без режима размышлений
    bench(make_generate(model, tokenizer), a.compiler, report=a.out / "bench_before.json", **judge)

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=a.lora_r,
        lora_alpha=a.lora_r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    stats = train(model, tokenizer, dataset(tokenizer, a.data), a)
    (a.out / "train_stats.json").write_text(json.dumps(stats.metrics, indent=2), encoding="utf-8")

    bench(make_generate(model, tokenizer), a.compiler, report=a.out / "bench_after.json", **judge)
    model.save_pretrained(a.out / "lora")
    tokenizer.save_pretrained(a.out / "lora")
    model.save_pretrained_gguf(str(a.out / "gguf"), tokenizer, quantization_method=a.quant)
    shutil.copy(a.data / "stats.json", a.out / "data_stats.json")


if __name__ == "__main__":
    main()
