"""Дообучение маленькой модели на Saltic (ZEP-151): Unsloth, QLoRA, бенч до и после, GGUF.

Работает на Kaggle с видеокартой (saltic_coder/kaggle_train.py ставит зависимости и зовёт его):

    python -m saltic_coder.train --data data --out out --compiler <saltic>/bootstrap/saltic --saltic-home <saltic>

Рецепт — из руководства Unsloth по Gemma 4 (unsloth.ai/docs/models/gemma-4/train): FastModel,
шаблон чата gemma-4 без размышлений, loss только по ответам, экспорт save_pretrained_gguf.
Чекпоинт — каждые --save-steps шагов в OUT/checkpoints: оборванный прогон продолжается с него.
--from-lora ПАПКА (ZEP-152) — доучивание готового адаптера: модель грузится вместе с ним, новый
адаптер не создаётся, а учится старый; --skip-bench-before — бенч «до» уже известен.
"""

# isort: split
# Unsloth — первым: он правит transformers и trl при импорте, иначе обучение без его ускорений.
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only

# isort: split
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import TrainerCallback
from transformers.trainer_callback import PrinterCallback
from trl import SFTConfig, SFTTrainer

from saltic_coder.bench import run as bench

USER_TURN, MODEL_TURN = "<|turn>user\n", "<|turn>model\n"  # разметка шаблона gemma-4
BATCH, ACCUM = 1, 8
STAGES = 6
T0 = time.time()


def stage(n, title, why):
    """Шапка этапа в лог: что делаем и зачем — лог читается как учебник, а не как шум."""
    print(
        f"\n{'═' * 72}\nЭТАП {n}/{STAGES} · {title}  (с начала {(time.time() - T0) / 60:.1f} мин)", flush=True
    )
    print(f"  зачем: {why}\n{'═' * 72}", flush=True)


def note(text):
    print(f"  · {text}", flush=True)


LEGEND = """  как читать строки обучения:
  · loss — насколько модель ошибается, угадывая следующий токен ответа. Падает — учится.
  · eval_loss — то же на отложенных файлах, которых она не видела. Это честная оценка.
  · loss падает, а eval_loss растёт — переобучение: модель зубрит, а не понимает.
  · grad_norm — сила шага; резкие скачки до сотен — обучение может сорваться.
  · learning_rate — размер шага: сначала разгон (warmup), потом плавно вниз (cosine)."""


class StepLog(TrainerCallback):
    """Строка в лог на каждую запись trainer, с подписями; проверка на eval — отдельной строкой.

    Полоса tqdm в лог Kaggle не годится: она перерисовывает строку, и всё слипается в одну."""

    LABELS = (("loss", "loss"), ("grad_norm", "сила шага"), ("learning_rate", "шаг обучения"))

    def __init__(self):
        self.start = time.time()
        self.best = None

    def on_log(self, args, state, control, logs=None, **_kwargs):  # подпись TrainerCallback
        logs = logs or {}
        done, total = state.global_step, state.max_steps or 1
        left = (time.time() - self.start) / max(done, 1) * (total - done) / 60
        head = f"шаг {done}/{total} ({done / total:.0%}) · осталось ~{left:.0f} мин"
        if "eval_loss" in logs:
            now = logs["eval_loss"]
            trend = (
                ""
                if self.best is None
                else (" ↓ лучше" if now < self.best else " ↑ хуже — следи: переобучение?")
            )
            self.best = now if self.best is None else min(self.best, now)
            print(f"  ✔ ПРОВЕРКА на eval · {head} · eval_loss {now:.4f}{trend}", flush=True)
        elif "loss" in logs:
            parts = [f"{name} {logs[key]:.4g}" for key, name in self.LABELS if key in logs]
            print(f"  {head} · " + " · ".join(parts), flush=True)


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
    steps = math.ceil(len(ds["train"]) / (BATCH * ACCUM) * a.epochs)
    note(f"шагов: {steps} (пример за раз: {BATCH}, копим {ACCUM} → один шаг на {BATCH * ACCUM} примеров)")
    note(f"чекпоинт и проверка на eval — каждые {a.save_steps} шагов")
    resumed = sorted(ckpt.glob("checkpoint-*"))
    if resumed:
        note(f"продолжаю с {resumed[-1].name}")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        args=SFTConfig(
            dataset_text_field="text",
            max_length=a.max_seq,
            per_device_train_batch_size=BATCH,
            gradient_accumulation_steps=ACCUM,
            num_train_epochs=a.epochs,
            learning_rate=a.lr,
            # transformers переименовал warmup_ratio в warmup_steps: 3 % шагов считаем сами
            warmup_steps=max(1, math.ceil(steps * 0.03)),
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
            disable_tqdm=True,  # ход — строками StepLog
        ),
        callbacks=[StepLog()],
    )
    trainer.remove_callback(PrinterCallback)  # без tqdm он печатает сырой словарь — дубль строк StepLog
    # учим только ответы: задача и контекст файла в loss не идут
    trainer = train_on_responses_only(trainer, instruction_part=USER_TURN, response_part=MODEL_TURN)
    return trainer.train(resume_from_checkpoint=bool(resumed))


def new_lora(model, r):
    stage(3, f"LoRA r={r}", "учим не всю модель, а маленькие добавки к её слоям: быстро и влезает в память")
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=r,
        lora_alpha=r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    model.print_trainable_parameters()
    return model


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
    ap.add_argument("--from-lora", type=Path, help="папка готового адаптера: доучиваем его, а не новый")
    ap.add_argument("--skip-bench-before", action="store_true", help="бенч «до» уже есть у прошлого прогона")
    ap.add_argument(
        "--export-only", action="store_true", help="только GGUF из --from-lora: без обучения и бенча"
    )
    ap.add_argument("--gguf-tmp", dest="gguf_tmp", type=Path, default=Path("/kaggle/temp/gguf"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    judge = {"saltic_home": a.saltic_home, "n": a.bench_n, "k": a.bench_n}

    source = a.from_lora or a.model
    stage(1, f"загрузка {source}", "базовая модель; в 4 битах (QLoRA) она влезает в видеокарту Kaggle")
    gpu = torch.cuda.get_device_properties(0)
    note(f"видеокарта: {gpu.name}, {gpu.total_memory / 2**30:.1f} ГБ; bf16: {torch.cuda.is_bf16_supported()}")
    if a.from_lora:
        base = json.loads((a.from_lora / "adapter_config.json").read_text(encoding="utf-8"))
        note(f"готовый адаптер: базовая модель {base.get('base_model_name_or_path')}, r={base.get('r')}")
    # папка адаптера вместо имени модели: Unsloth сам грузит базовую модель и надевает адаптер
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(source), dtype=None, max_seq_length=a.max_seq, load_in_4bit=not a.full_precision
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")  # без режима размышлений
    note(f"занято памяти видеокарты: {torch.cuda.memory_allocated() / 2**30:.1f} ГБ")

    if a.export_only:
        stage(6, "только сборка GGUF", "адаптер уже обучен — склеиваем его с моделью и жмём в 4 бита")
        export_gguf(model, tokenizer, a)
        return

    if a.skip_bench_before:
        stage(2, "бенч до обучения — пропуск", "точка отсчёта уже есть у прошлого прогона")
    else:
        stage(2, "бенч до обучения", "точка отсчёта: что модель умеет на Saltic сейчас")
        note(f"{a.bench_n} ответа на задачу; судья — компилятор Saltic и вывод программы")
        bench(make_generate(model, tokenizer), a.compiler, report=a.out / "bench_before.json", **judge)

    if a.from_lora:
        stage(3, "LoRA — готовый адаптер", "учим дальше те же добавки к слоям, новые не создаём")
        lora = [p for n, p in model.named_parameters() if "lora_" in n]
        for p in lora:
            p.requires_grad_(True)  # адаптер с диска может прийти замороженным — тогда учить нечего
        note(f"слоёв адаптера: {len(lora)}, обучаемых чисел: {sum(p.numel() for p in lora):,}")
        model.print_trainable_parameters()
    else:
        model = new_lora(model, a.lora_r)

    stage(4, "данные", "пары «задача → код на Saltic» из твоих репозиториев, в шаблоне чата модели")
    ds = dataset(tokenizer, a.data)
    note(f"train: {len(ds['train'])} примеров, eval: {len(ds['eval'])} (eval — файлы, которых нет в train)")
    note("пример (начало):\n" + ds["train"][0]["text"][:600])

    stage(5, "обучение", "модель видит задачу и учится выдавать ответ; loss считается только по ответу")
    print(LEGEND, flush=True)
    stats = train(model, tokenizer, ds, a)
    (a.out / "train_stats.json").write_text(json.dumps(stats.metrics, indent=2), encoding="utf-8")
    note(f"итог обучения: {json.dumps(stats.metrics)}")

    stage(6, "бенч после и сохранение", "сравнить с этапом 2 и выгрузить модель для дома (GGUF, 4 бита)")
    bench(make_generate(model, tokenizer), a.compiler, report=a.out / "bench_after.json", **judge)
    model.save_pretrained(a.out / "lora")
    tokenizer.save_pretrained(a.out / "lora")
    shutil.copy(a.data / "stats.json", a.out / "data_stats.json")
    note("адаптер LoRA сохранён; собираю GGUF — это llama.cpp, займёт минут 10")
    # Экспорт пишет 16-битную копию, f16 GGUF и только потом q4 — ~21 ГБ разом, а в /kaggle/working
    # их 19 (прогон версии 2 упал на этом). Собираем на временном диске, в вывод — только итоговый файл.
    shutil.rmtree(a.out / "checkpoints", ignore_errors=True)  # обучение кончилось, место нужнее
    export_gguf(model, tokenizer, a)


def export_gguf(model, tokenizer, a):
    """GGUF на временном диске → в вывод только итоговый квант. Нет файла — громкий отказ."""
    model.save_pretrained_gguf(str(a.gguf_tmp), tokenizer, quantization_method=a.quant)
    (a.out / "gguf").mkdir(exist_ok=True)
    # Unsloth дописывает к папке «_gguf» (/kaggle/temp/gguf → gguf_gguf): прогон версии 4 искал
    # только в самой папке и молча потерял файл. Ищем во всех папках с этим началом.
    for d in a.gguf_tmp.parent.glob(f"{a.gguf_tmp.name}*"):
        for f in d.rglob("*.gguf"):
            if a.quant.lower() in f.name.lower():
                shutil.move(f, a.out / "gguf" / f.name)
    found = sorted((a.out / "gguf").glob("*.gguf"))
    for f in found:
        note(f"{f.name}: {f.stat().st_size / 2**30:.2f} ГБ")
    if not found:
        raise SystemExit(f"GGUF {a.quant} не найден рядом с {a.gguf_tmp} — в вывод ничего не попало")
    note(f"готово за {(time.time() - T0) / 60:.0f} мин")


if __name__ == "__main__":
    main()
