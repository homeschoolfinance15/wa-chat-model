"""Stage 4: training.

  python src/train.py stage1 [--config c.yaml]   one LoRA on the whole group, merged into the base
                                                  -> adapters/shared + models/group-base + adapters/manifest.json
Smoke-test flags (tiny CPU runs): --limit N (rows per split), --max-steps N, --max-len N.

Uses Unsloth when train.backend is "unsloth" and it is installed, else transformers + PEFT.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, read_jsonl, rpath  # noqa: E402

# (unsloth must be imported before transformers/peft when it is used: done lazily in stage1)


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def write_manifest(path: Path, m: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=2, ensure_ascii=False))


def free():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def training_args(out_dir, sc: dict, n_train: int, eval_steps: int | None, max_steps: int | None, seed: int,
                  grad_ckpt: bool = True):
    """TrainingArguments across transformers 4.x/5.x (only passes kwargs the installed version knows)."""
    from transformers import TrainingArguments
    from lm import compute_dtype, has_cuda
    import torch
    eff = sc["per_device_batch_size"] * sc["grad_accum"]
    total = max_steps or math.ceil(n_train / eff) * sc["num_epochs"]
    kw = dict(
        output_dir=str(out_dir), per_device_train_batch_size=sc["per_device_batch_size"],
        per_device_eval_batch_size=sc["per_device_batch_size"], gradient_accumulation_steps=sc["grad_accum"],
        num_train_epochs=sc["num_epochs"], max_steps=max_steps or -1, learning_rate=sc["learning_rate"],
        lr_scheduler_type=sc["lr_scheduler"], warmup_steps=max(1, round(sc["warmup_ratio"] * total)),
        weight_decay=sc.get("weight_decay", 0.0), logging_steps=1,
        eval_strategy="steps" if eval_steps else "no", eval_steps=eval_steps,
        save_strategy="steps" if eval_steps else "no", save_steps=eval_steps or 500,
        load_best_model_at_end=bool(eval_steps), metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=2, seed=seed, report_to="none", remove_unused_columns=False,
        bf16=has_cuda() and compute_dtype() == torch.bfloat16,
        fp16=has_cuda() and compute_dtype() == torch.float16,
        optim="paged_adamw_8bit" if has_cuda() else "adamw_torch",
        gradient_checkpointing=has_cuda() and grad_ckpt, use_cpu=not has_cuda(),
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "group_by_length" in params:            # transformers 4.x
        kw["group_by_length"] = True
    elif "train_sampling_strategy" in params:  # transformers 5.x
        kw["train_sampling_strategy"] = "group_by_length"
    if "gradient_checkpointing_kwargs" in params and has_cuda() and grad_ckpt:
        kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return TrainingArguments(**{k: v for k, v in kw.items() if k in params}), total


def make_trainer(model, tok, args, train_ds, val_ds):
    from transformers import DataCollatorForSeq2Seq, Trainer
    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)
    kw = dict(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator)
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        kw["processing_class"] = tok
    else:
        kw["tokenizer"] = tok
    return Trainer(**kw)


def lora_config(sc: dict, targets: list[str]):
    from peft import LoraConfig
    return LoraConfig(r=sc["lora_r"], lora_alpha=sc["lora_alpha"], lora_dropout=sc["lora_dropout"],
                      target_modules=targets, bias="none", task_type="CAUSAL_LM")


def speaker_table(base: dict, after: dict, label_after: str) -> str:
    lines = [f"{'speaker':24s} {'base':>7s} {label_after:>11s} {'change':>7s}"]
    for s, b in sorted(base["speakers"].items(), key=lambda x: x[0].lower()):
        a = after["speakers"].get(s)
        lines.append(f"{s:24s} {b:7.3f} {a:11.3f} {(a - b) / b:+7.1%}" if a is not None else f"{s:24s} {b:7.3f}")
    return "\n".join(lines)


# ====================================================================== stage 1
def stage1(cfg: dict, a) -> None:
    tc, s1, P = cfg["train"], cfg["train"]["stage1"], cfg["paths"]
    max_len = a.max_len or tc["max_seq_length"]
    use_unsloth = tc.get("backend") == "unsloth"
    if use_unsloth:
        try:
            import unsloth  # noqa: F401  (must come before transformers/peft)
            from unsloth import FastLanguageModel
        except ImportError:
            print("unsloth not installed -> transformers + PEFT backend")
            use_unsloth = False

    from lm import eval_losses, load_causal_lm, ppl, to_dataset

    train_rows = read_jsonl(rpath(P["train"]))
    val_rows = read_jsonl(rpath(P["val"]))
    if a.limit:
        rng = random.Random(0)
        train_rows, val_rows = rng.sample(train_rows, min(a.limit, len(train_rows))), rng.sample(val_rows, min(a.limit, len(val_rows)))
    print(f"train {len(train_rows)} rows, val {len(val_rows)} rows, backend {'unsloth' if use_unsloth else 'hf'}")

    if use_unsloth:
        model, tok = FastLanguageModel.from_pretrained(
            tc["base_model"], max_seq_length=max_len, load_in_4bit=tc["load_in_4bit"], dtype=None)
        model = FastLanguageModel.get_peft_model(
            model, r=s1["lora_r"], lora_alpha=s1["lora_alpha"], lora_dropout=s1["lora_dropout"],
            target_modules=tc["target_modules"], bias="none", use_gradient_checkpointing="unsloth",
            random_state=tc["seed"])
    else:
        from peft import get_peft_model, prepare_model_for_kbit_training
        from lm import has_cuda
        model, tok = load_causal_lm(tc["base_model"], tc["load_in_4bit"])
        if has_cuda() and tc["load_in_4bit"]:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, lora_config(s1, tc["target_modules"]))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.print_trainable_parameters()

    train_ds, val_ds = to_dataset(train_rows, tok, max_len), to_dataset(val_rows, tok, max_len)
    eff = s1["per_device_batch_size"] * s1["grad_accum"]
    steps_per_epoch = math.ceil(len(train_ds) / eff)
    eval_steps = a.eval_steps or min(s1["eval_steps"], max(1, steps_per_epoch // 2))
    # Unsloth already applied its own gradient checkpointing in get_peft_model
    args, total = training_args(rpath(P["checkpoints"]) / "stage1", s1, len(train_ds), eval_steps, a.max_steps,
                                tc["seed"], grad_ckpt=not use_unsloth)
    print(f"{steps_per_epoch} steps/epoch, {total} steps total, eval every {eval_steps}")

    # LoRA B starts at zero, so the model is still exactly the base model here.
    print("baseline (base model) val loss…")
    base = eval_losses(model, tok, val_rows, max_len)
    print(f"  base: all {base['all']:.4f} (ppl {ppl(base['all']):.2f})  A {base['A']}  B {base['B']}")

    trainer = make_trainer(model, tok, args, train_ds, val_ds)
    trainer.train()
    model.eval()
    after = eval_losses(model, tok, val_rows, max_len)
    verdict = "BEATS base" if after["all"] < base["all"] else "DOES NOT beat base — check data / lr"
    print(f"\ngroup-base val loss {after['all']:.4f} vs base {base['all']:.4f}: {verdict}")
    print(f"best checkpoint: {trainer.state.best_model_checkpoint}")
    print("\nper-speaker val loss (B replies):\n" + speaker_table(base, after, "group-base"))

    shared = rpath(P["adapters"]) / "shared"
    model.save_pretrained(str(shared))
    tok.save_pretrained(str(shared))
    metrics = {"base_model": tc["base_model"], "base": base, "group_base": after,
               "best_checkpoint": trainer.state.best_model_checkpoint, "log_history": trainer.state.log_history}
    (rpath(P["adapters"]) / "stage1_metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    print(f"-> {shared}")

    # ---- merge shared adapter into the base -> models/group-base (16-bit)
    gb = rpath(P["group_base"])
    if gb.exists():
        shutil.rmtree(gb)
    print(f"merging -> {gb} …")
    if use_unsloth:
        model.save_pretrained_merged(str(gb), tok, save_method="merged_16bit")
        del trainer, model
        free()
    else:
        del trainer, model
        free()
        merge_hf(tc["base_model"], shared, gb)

    man_path = rpath(P["adapters"]) / "manifest.json"
    man = read_manifest(man_path)
    man.update({"base_model": tc["base_model"], "group_base": P["group_base"],
                "shared_adapter": str(Path(P["adapters"]) / "shared"),
                "stage1": {"val_loss_base": base["all"], "val_loss_group_base": after["all"]}})
    write_manifest(man_path, man)
    print("stage 1 done.")


def merge_hf(base_id: str, adapter: Path, out: Path) -> None:
    """Load the base in 16-bit (not 4-bit: merging into quantized weights is lossy), merge, save."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lm import compute_dtype, has_cuda
    dtype = compute_dtype() if has_cuda() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, device_map="auto" if has_cuda() else None,
                                                low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(str(out), safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(str(out))
    del base, merged
    free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stage1"])
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int, help="smoke test: rows per split")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--eval-steps", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    stage1(cfg, a)


if __name__ == "__main__":
    main()
