#!/usr/bin/env python3
"""
NTL v2 — Member 2 training kernel: Qwen3-8B-Base LoRA-24, two-stage.

  v4 RESTRUCTURE (2026-12-08) — read this before judging the config:
  v3 ran healthy on ONE T4 but Kaggle cancelled it at exactly 12 h at
  step 229/7,722 (~190 s/step): the full two-stage recipe needs ~17 days
  on a single T4, so it can NEVER finish inside Kaggle's 12 h limit.
  v4 therefore restructures around a hard token budget (measured on the
  real data with the Qwen3 tokenizer: train/pool mean ~146 tokens,
  median 130, p99 ~320):
    - Stage 1 (pool pretrain) is DROPPED. The adapter + head start
      fresh and train on train.csv only. (The published 0.5953 used a
      full stage 1; v4's OOF is expected below it — M2's job in the
      fusion is decoder diversity, and a finished member beats a
      cancelled one. M1 already carries the pool-pretrained signal.)
    - Stage 2 keeps the EXACT validation structure: 5-fold
      GroupKFold(prompt_id), k=2-subsampled OOF (50 reps) as the
      decision metric, fold models train on train folds ONLY, then a
      final model on all 2,699 rows. Only the epoch count changes:
      2 -> 1 (folds and final), LR unchanged at 5e-5.
    - max_len 512 -> 160 (mean capped length 121 vs 147 full; the
      median row is 130 tokens so most rows are untouched; ~38% of
      rows are longer than 160 and lose their tail).
    - group_by_length=True (Trainer LengthGroupedSampler over a
      precomputed "length" column): v3 padded every micro-batch to the
      batch max (~258 tokens for random batches of 8); grouped batches
      pad to ~128, roughly halving padded tokens per step.
    - Micro-batch 8x accum 4 -> 32 x accum 1 (eff. batch still 32):
      amortises the per-micro-batch bitsandbytes dequant cost of the
      8B 4-bit base over 4x more rows.
    - Outputs (oof npz + training_summary.json) are written BEFORE the
      final-model training, so a late cancellation still leaves the
      K2 OOF recoverable from the kernel output (M1 v2 precedent:
      files written to /kaggle/working survive a cancellation).
  Estimated wall time: ~423 optimizer steps, ~1.65M training tokens.
  At v3's measured 43 tok/s that is ~10.5 h of training in the worst
  case; with the padding recovery alone the effective rate rises to
  ~55-70 tok/s, i.e. ~7-8.5 h, plus ~1 h of inference/startup —
  inside the 12 h limit with margin in the expected case.

  v6 FIXES (2026-12-08) — v5's two measured failures, both addressed:
  (1) v5 ERRORED at t=8,311 s (~2 h 19 m) at fold-0 OOF prediction:
  RuntimeError "mat1 is on cuda:0, different from other tensors on
  cpu" in Qwen3Classifier.forward -> self.classifier. The wrapper's
  nn.Linear head is built on CPU; during training the Trainer moves
  it to the GPU, but load_member() (the eval path) never did. Fix:
  load_member now pins model.classifier to cuda:0 after loading the
  head state dict. No OOF was recoverable from v5 (the crash hit the
  first prediction, before any OOF write; output held only the fresh
  stage-1 adapter).
  (2) v5's fold-0 train_runtime was 8,104 s for 68 steps = ~119 s/step
  (ungrouped batches padding to ~158): at that rate the full 425-step
  run is ~14 h — past the 12 h cap even without the crash. Fix: a
  self-contained SortishSampler (megabatch length grouping, supplied
  via Trainer._get_train_sampler since transformers v5 removed the
  TrainingArguments kwargs) restores grouped padding (~118), and
  max_len 160 -> 144 trims the tail. Expected step ~89 s, total
  ~10.5 h training + ~0.4 h predictions/loads/startup — inside the
  cap with ~1 h margin. Validation structure unchanged.

  Original recipe (v1-v3): stage 1 = LoRA fine-tune on the public Open
  Pool v18 (~122k rows, cap 7,000/label), 2 epochs, LR 1e-4; stage 2 =
  continue the same adapter on train.csv, LR 5e-5, 2 epochs.
  Published reference (RECON.md section 4, lever 1): Qwen3-8B-Base LoRA-24
  two-stage, published OOF 0.5953; decoder diversity member, expected
  +0.03-0.06 to the fusion. (LRs below are standard QLoRA values, NOT
  copied from any public notebook — public constants are decoy-suspect,
  RECON section 3.4. Judge this member only on our own k=2 OOF.)

  Architecture: 4-bit NF4 base (bitsandbytes) + LoRA r=24 on all
  attention+MLP projections, classifier head (single Linear) on the
  last-non-pad-token hidden state (Lucas Boesen lineage). Prompt-centering
  of log-probs is computed as an OOF diagnostic only (raw probs are what
  the npz ships; fusion decides whether centering is used).

  Honest validation: identical doctrine to M1 — 5-fold GroupKFold on
  prompt_id over train.csv; fold models start from the stage-1 adapter and
  train on train folds ONLY. Decision metric = k=2-subsampled OOF balanced
  accuracy (printed as K2_OOF_BALANCED_ACCURACY). Typography masks are NOT
  applied here — they live at fusion time.

Inputs (attach in kernel-metadata.json; internet is ON at runtime since
  v2 — the bootstrap below pip-installs bitsandbytes, which the Kaggle
  image does not ship):
  - competition name-that-llm            (train.csv)
  - dataset ibet01/ntl-pool-stage1-prepared (pool_stage1.parquet, preferred)
    and/or dataset crtproduction/name-that-llm-open-pool (raw fallback)
  - base model qwen-lm/qwen-3 Transformers 8b-base v1 (Kaggle Model),
    located by scanning /kaggle/input for a config.json with
    model_type == "qwen3" and hidden_size == 4096. Override with env
    BASE_MODEL_DIR. If nothing is found the script falls back to the HF
    hub id, which only works with internet ON (pre-flight sessions).

Outputs (in /kaggle/working):
  qwen3_lora_stage1/          stage-1 adapter + head + tokenizer
  qwen3_lora_stage2_final/    final adapter + head + tokenizer + label_map.json
  oof_qwen3_lora.npz          OOF ids / y_true / probs (same keys as M1)
  training_summary.json       all reported numbers

Hardware: Kaggle T4 x2 (16 GB each) attached, but since v3 the run uses
ONE T4 only: the 8B base does NOT fit one T4 in bf16 (~16 GB weights
alone), so it is loaded 4-bit NF4 (~4.5 GB) pinned to cuda:0 via
device_map={"": "cuda:0"} with CUDA_VISIBLE_DEVICES=0. v2's
device_map="auto" sharding across both T4s conflicted with the Trainer's
DataParallel wrap and died at step 0 (cuda:0 vs cuda:1 tensors). LoRA +
head are the only trainable weights (~65M params). v4: per-device batch
32 x grad-accum 1 (eff. 32), group_by_length on, gradient checkpointing
still on (via PEFT kbit-prep). Estimated wall time: see the v4 note at
the top (~7-9.5 h expected; ~11 h at v3's exact efficiency).

transformers v5 notes (the M1 lesson — see kernel-v2-train/RUN-STATUS.md):
  - TrainingArguments.warmup_ratio was REMOVED in v5; warmup_steps as a
    float in [0, 1) is the v5 spelling of a ratio. Used below.
  - from_pretrained's torch_dtype was renamed to dtype in v5; load_base()
    tries dtype= first and falls back to torch_dtype= on TypeError.
  - Trainer.compute_loss in v5 passes num_items_in_batch; the override
    below swallows it via **kw (same as M1).
  - Gradient checkpointing is enabled on the backbone by PEFT's
    prepare_model_for_kbit_training, NOT via TrainingArguments (the
    wrapper module is a plain nn.Module, not a PreTrainedModel).
"""
from __future__ import annotations

# v3 FIX (2026-12-07): force a single visible GPU BEFORE torch is imported
# anywhere (all torch imports in this script are lazy, inside functions).
# v2 died at step 0/3862 with "Expected all tensors to be on the same
# device, cuda:0 and cuda:1": device_map="auto" sharded the base across
# both T4s while HF Trainer wrapped the classifier in DataParallel, and
# the two are incompatible. With only cuda:0 visible, the Trainer sees
# one GPU, no DataParallel is created, and the whole 4-bit 8B model
# (~4.5 GB) sits on a single T4. load_base() additionally pins
# device_map={"": "cuda:0"} so the placement cannot drift.
import os as _os_single_gpu

_os_single_gpu.environ["CUDA_VISIBLE_DEVICES"] = "0"
del _os_single_gpu

import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# --------------------------------------------------------------------------
# Config (env-overridable)
# --------------------------------------------------------------------------
CFG = {
    "pool_cap_per_label": int(os.environ.get("POOL_CAP", "7000")),
    # v4: 512 -> 160; v6: -> 144 (time budget — v5 measured 119 s/step at
    # cap 160 ungrouped, which puts the full 425-step run at ~14 h, past
    # the 12 h cap; see the v6 header note)
    "max_len": 144,
    "group_by_length": True,         # v6: SortishSampler in make_trainer
    # Stage 1
    "stage1_epochs": float(os.environ.get("STAGE1_EPOCHS", "2.0")),
    "stage1_lr": 1e-4,               # standard QLoRA LR (see header note)
    # v4: stage1_rows -1 = SKIP stage 1, fresh adapter+head as the
    # stage-1 init (0 still means "full pool", >0 a stratified cap).
    "stage1_rows": int(os.environ.get("STAGE1_ROWS", "-1")),
    "shard_index": int(os.environ.get("SHARD_INDEX", "0")),
    "shard_count": int(os.environ.get("SHARD_COUNT", "1")),
    "init_adapter": os.environ.get("INIT_ADAPTER", ""),  # continue-from dir
    # Stage 2 (v4: 1 epoch — token budget, see header note; LR unchanged)
    "stage2_epochs": 1.0,
    "stage2_lr": 5e-5,
    "stage2_bs": 32,
    # Shared (v4: micro-batch 32 x accum 1, eff. batch still 32)
    "per_device_bs": 32,
    "grad_accum": 1,
    # NOTE (transformers v5): warmup_ratio was removed; warmup_steps as a
    # float < 1 is a ratio of total steps in v5 (3% — mirrors M1's fix).
    "warmup_steps": 0.03,
    "lora_r": 24,
    "lora_alpha": 48,
    "lora_dropout": 0.05,
    "adapter_save_steps": int(os.environ.get("ADAPTER_SAVE_STEPS", "500")),
    "n_splits": 5,
    "k2_reps": 50,          # Monte-Carlo repetitions of the k=2 subsample
    "working": os.environ.get("WORKING_DIR", "/kaggle/working"),
}

LABELS = [  # exact strings from the competition Overview (RECON section 1)
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]
HIDDEN_SIZE = 4096  # Qwen3-8B config.hidden_size (also the scan signature)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_one(patterns: list[str], what: str) -> str:
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            print(f"[inputs] {what}: {hits[0]}")
            return hits[0]
    raise FileNotFoundError(f"could not locate {what}; tried {patterns}")


def find_base_model() -> str:
    """Locate an attached Qwen3-8B dir (model_type qwen3, hidden 4096)."""
    env = os.environ.get("BASE_MODEL_DIR")
    if env and os.path.isdir(env):
        print(f"[inputs] base model (env): {env}")
        return env
    candidates = []
    for cfg_path in glob.glob("/kaggle/input/**/config.json", recursive=True):
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
        except Exception:
            continue
        if cfg.get("model_type") == "qwen3":
            candidates.append((cfg.get("hidden_size", 0),
                               str(Path(cfg_path).parent)))
    match = [p for hs, p in candidates if hs == HIDDEN_SIZE]
    if match:
        # prefer a dir that also ships tokenizer files
        for p in match:
            if os.path.exists(os.path.join(p, "tokenizer_config.json")):
                print(f"[inputs] base model (attached, 8B): {p}")
                return p
        print(f"[inputs] base model (attached, 8B): {match[0]}")
        return match[0]
    print("[inputs] WARNING: no attached Qwen3-8B found; falling back to "
          "HF hub id 'Qwen/Qwen3-8B-Base' (needs internet ON).")
    return "Qwen/Qwen3-8B-Base"


def load_pool() -> pd.DataFrame:
    """Stage-1 data: prepared pool if attached, else raw Open Pool + inline prep.

    Identical logic to M1's train_modernbert.py so both members train on
    exactly the same rows.
    """
    prepared = glob.glob("/kaggle/input/**/pool_stage1.parquet", recursive=True)
    if prepared:
        df = pd.read_parquet(prepared[0])[["text", "model"]]
        print(f"[data] stage-1 pool (prepared): {prepared[0]} rows={len(df):,}")
        return df
    raw_path = find_one(["/kaggle/input/**/ntl_open_pool.parquet"],
                        "raw open pool parquet")
    pool = pd.read_parquet(raw_path, columns=["text", "model", "n_words"])
    pool = pool[pool["model"].isin(LABELS)]
    pool = pool[(pool["n_words"] >= 30) & (pool["n_words"] <= 300)]
    pool = pool[~pool["text"].str.contains("```", regex=False)]
    pool = pool.drop_duplicates(subset=["text"])
    cap = CFG["pool_cap_per_label"]
    if cap > 0:
        pool = (pool.groupby("model", group_keys=False)
                    .apply(lambda g: g.sample(n=min(len(g), cap),
                                              random_state=SEED)))
    pool = pool.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    print(f"[data] stage-1 pool (inline prep, cap={cap}): rows={len(pool):,}")
    print("[data] per-label:", pool["model"].value_counts().to_dict())
    return pool[["text", "model"]]


def class_weights_for(df: pd.DataFrame):
    import torch
    counts = df["model"].value_counts()
    w = np.array([len(df) / (len(LABELS) * max(counts.get(lab, 0), 1))
                  for lab in LABELS], dtype=np.float32)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# --------------------------------------------------------------------------
# Model: 4-bit Qwen3 backbone + LoRA + linear head on last-token hidden
# --------------------------------------------------------------------------
def load_base(backbone_path: str, *, for_training: bool):
    """Load the Qwen3 transformer body (no LM head) in 4-bit NF4."""
    import torch
    from transformers import AutoModel, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    # v3: single-device placement (see the CUDA_VISIBLE_DEVICES note at the
    # top of this file) — device_map="auto" + DataParallel killed v2 at
    # step 0. {"": "cuda:0"} pins every module to the one visible GPU.
    kwargs = dict(quantization_config=bnb, device_map={"": "cuda:0"},
                  attn_implementation="sdpa")
    try:
        # transformers v5 spelling
        model = AutoModel.from_pretrained(backbone_path,
                                          dtype=torch.bfloat16, **kwargs)
    except TypeError:
        # pre-v5 spelling
        model = AutoModel.from_pretrained(backbone_path,
                                          torch_dtype=torch.bfloat16,
                                          **kwargs)
    model.config.use_cache = False
    return model


def build_classifier(base_path: str, *, adapter_dir: str = "",
                     for_training: bool = True):
    """Qwen3Classifier: (backbone + LoRA) -> last-token pool -> Linear head.

    adapter_dir empty  -> fresh LoRA adapter (stage 1 from scratch).
    adapter_dir set    -> load that adapter trainable (stage 2 / resume)
                          or frozen-eval (prediction).
    """
    import torch
    from torch import nn

    class Qwen3Classifier(nn.Module):
        def __init__(self, backbone, hidden: int):
            super().__init__()
            self.backbone = backbone
            self.classifier = nn.Linear(hidden, len(LABELS))
            # Trainer reads .config in a few places; expose backbone's.
            self.config = backbone.config

        def forward(self, input_ids=None, attention_mask=None, labels=None):
            out = self.backbone(input_ids=input_ids,
                                attention_mask=attention_mask)
            h = out.last_hidden_state                    # (B, T, H)
            # last non-pad token per row (right padding)
            idx = attention_mask.sum(dim=1) - 1          # (B,)
            pooled = h[torch.arange(h.size(0), device=h.device), idx]
            logits = self.classifier(pooled.float())
            return {"logits": logits}

    backbone = load_base(base_path, for_training=for_training)
    if for_training:
        # Canonical QLoRA order: kbit-prep the raw base FIRST (enables
        # gradient checkpointing + input grads), then attach the adapter.
        from peft import prepare_model_for_kbit_training
        backbone = prepare_model_for_kbit_training(
            backbone, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    if adapter_dir:
        from peft import PeftModel
        backbone = PeftModel.from_pretrained(backbone, adapter_dir,
                                             is_trainable=for_training)
    else:
        from peft import LoraConfig, TaskType, get_peft_model
        lora_cfg = LoraConfig(
            r=CFG["lora_r"],
            lora_alpha=CFG["lora_alpha"],
            lora_dropout=CFG["lora_dropout"],
            bias="none",
            target_modules=LORA_TARGET_MODULES,
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        backbone = get_peft_model(backbone, lora_cfg)
    model = Qwen3Classifier(backbone, HIDDEN_SIZE)
    return model


def save_member(model, out_dir: str, tokenizer, extra: dict | None = None):
    """Save adapter + classifier head + tokenizer + member config."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(str(out))       # adapter weights/config
    import torch
    torch.save(model.classifier.state_dict(), out / "classifier_head.pt")
    tokenizer.save_pretrained(str(out))
    meta = {"member": "qwen3_lora", "base_model_type": "qwen3",
            "hidden_size": HIDDEN_SIZE, "pooling": "last_token",
            "lora_r": CFG["lora_r"], "lora_alpha": CFG["lora_alpha"],
            "target_modules": LORA_TARGET_MODULES,
            "labels": LABELS, "label2id": LABEL2ID}
    if extra:
        meta.update(extra)
    (out / "member_config.json").write_text(json.dumps(meta, indent=2))
    print(f"[save] member -> {out_dir}")


def load_member(base_path: str, member_dir: str, tokenizer):
    """Rebuild a trained member for prediction."""
    import torch
    model = build_classifier(base_path, adapter_dir=member_dir,
                             for_training=False)
    head = torch.load(Path(member_dir) / "classifier_head.pt",
                      map_location="cpu")
    model.classifier.load_state_dict(head)
    # v6 fix: the wrapper's nn.Linear head is constructed on CPU and only
    # the Trainer ever moved it to the GPU — the eval path has no Trainer,
    # so v5 died at fold-0 prediction with "mat1 is on cuda:0, different
    # from other tensors on cpu" (classifier weight still on CPU). Pin the
    # head to the backbone's device explicitly.
    model.classifier.to("cuda:0")
    model.eval()
    return model


# --------------------------------------------------------------------------
# Training helpers
# --------------------------------------------------------------------------
def build_dataset(df: pd.DataFrame, tokenizer, max_len: int):
    from datasets import Dataset
    texts = df["text"].astype(str).tolist()
    enc = tokenizer(texts, truncation=True, max_length=max_len)
    ds = Dataset.from_dict({
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": [LABEL2ID[m] for m in df["model"]],
        # v4: consumed by the Trainer's LengthGroupedSampler when
        # group_by_length=True (our Collator ignores extra keys, and
        # the sampler falls back to input_ids lengths if this column
        # is stripped by remove_unused_columns).
        "length": [len(ids) for ids in enc["input_ids"]],
    })
    return ds


class Collator:
    """Pad input_ids/attention_mask to the batch max; stack labels."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        maxlen = max(len(f["input_ids"]) for f in features)
        input_ids, attn, labels = [], [], []
        for f in features:
            ids = list(f["input_ids"])
            am = list(f["attention_mask"])
            pad = maxlen - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad)
            attn.append(am + [0] * pad)
            labels.append(int(f["labels"]))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def make_trainer(model, train_ds, *, lr, epochs, bs, accum, class_weights,
                 output_dir, pad_token_id, save_adapter_dir: str = ""):
    import torch
    from transformers import (Trainer, TrainerCallback, TrainingArguments)

    class SortishSampler(torch.utils.data.Sampler):
        """Length-grouped ("sortish") index sampler — v6 replacement for
        the group_by_length TrainingArguments path that transformers v5
        removed (its absence also cost v5 its padding efficiency: v5
        measured 119 s/step with random batches padded to ~158 tokens).

        Shuffles all indices, sorts within megabatches of 50 batches by
        sequence length (descending) and yields in that order, so the
        Trainer's sequential batching pads each batch to a near-uniform
        length (~118 at cap 144) instead of the batch max of random draws.
        The batch holding the single longest row is moved first so a
        memory blow-up surfaces immediately. Pure index ordering: every
        row is yielded exactly once per epoch; the fold/validation
        structure is untouched.
        """

        def __init__(self, lengths, batch_size: int, seed: int = SEED):
            self.lengths = list(lengths)
            self.batch_size = int(batch_size)
            self.seed = int(seed)
            self._epoch = 0

        def __len__(self):
            return len(self.lengths)

        def __iter__(self):
            rng = np.random.RandomState(self.seed + self._epoch)
            self._epoch += 1
            idx = rng.permutation(len(self.lengths))
            mega = 50 * self.batch_size
            ordered = []
            for s in range(0, len(idx), mega):
                part = idx[s:s + mega]
                ordered.extend(sorted(part, key=lambda i: -self.lengths[i]))
            batches = [ordered[s:s + self.batch_size]
                       for s in range(0, len(ordered), self.batch_size)]
            if batches:
                longest_pos = max(range(len(self.lengths)),
                                  key=lambda i: self.lengths[i])
                for bi, b in enumerate(batches):
                    if longest_pos in b:
                        batches.insert(0, batches.pop(bi))
                        break
            return iter([i for b in batches for i in b])

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            # v5 passes num_items_in_batch in **kw — swallowed, as in M1.
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss_fct = torch.nn.CrossEntropyLoss(
                weight=class_weights.to(outputs["logits"].device)
                if class_weights is not None else None)
            loss = loss_fct(outputs["logits"].view(-1, len(LABELS)),
                            labels.view(-1))
            return (loss, outputs) if return_outputs else loss

        def _get_train_sampler(self, train_dataset=None, *a, **kw):
            # v6: supply the length-grouped sampler directly (the v5
            # TrainingArguments kwargs for it no longer exist). Lengths
            # come from the "length" column when it survived column
            # removal, else are computed from input_ids.
            ds = (train_dataset if train_dataset is not None
                  else self.train_dataset)
            try:
                lengths = ds["length"]
            except Exception:
                lengths = [len(ids) for ids in ds["input_ids"]]
            bs = (self.args.per_device_train_batch_size
                  * self.args.gradient_accumulation_steps)
            return SortishSampler(lengths, bs, seed=self.args.seed)

    callbacks = []
    if save_adapter_dir:
        # Crash insurance: snapshot adapter+head every N steps into
        # /kaggle/working (TrainingArguments save_strategy stays "no" —
        # the wrapper is a plain nn.Module, Trainer checkpoints of it
        # would not round-trip the PEFT/head split).
        class AdapterSaver(TrainerCallback):
            def on_step_end(self, args, state, control, model=None, **kw):
                if (state.global_step > 0
                        and state.global_step % CFG["adapter_save_steps"] == 0):
                    ckpt = f"{save_adapter_dir}_step{state.global_step}"
                    try:
                        save_member(model, ckpt, _TOKENIZER)
                        print(f"[ckpt] adapter snapshot -> {ckpt}")
                    except Exception as e:  # never kill training over a ckpt
                        print(f"[ckpt] WARNING snapshot failed: {e}")
        callbacks.append(AdapterSaver())

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=accum,
        num_train_epochs=epochs,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=CFG["warmup_steps"],  # v5: float < 1 = ratio (see CFG)
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=False,  # enabled on backbone via PEFT prep
        optim="adamw_torch",
        logging_steps=20,
        # v5: group_by_length/length_column_name REMOVED — transformers v5
        # dropped the kwarg (TypeError killed v4 at fold-0 trainer build).
        save_strategy="no",
        report_to=[],
        seed=SEED,
        dataloader_num_workers=4,
        remove_unused_columns=True,
    )
    return WeightedTrainer(
        model=model, args=args, train_dataset=train_ds,
        data_collator=Collator(pad_token_id), callbacks=callbacks,
    )


_TOKENIZER = None  # set in main(); used by the AdapterSaver callback


def predict_probs(base_path: str, member_dir: str, df: pd.DataFrame,
                  tokenizer, max_len: int, bs: int = 32) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader, Dataset as TorchDataset

    class DS(TorchDataset):
        def __len__(self):
            return len(df)
        def __getitem__(self, i):
            return tokenizer(str(df["text"].iloc[i]), truncation=True,
                             max_length=max_len)

    collator = Collator(tokenizer.pad_token_id)
    def collate(batch):
        feats = [{"input_ids": b["input_ids"],
                  "attention_mask": b["attention_mask"], "labels": 0}
                 for b in batch]
        out = collator(feats)
        out.pop("labels")
        return out

    model = load_member(base_path, member_dir, tokenizer)
    probs = np.zeros((len(df), len(LABELS)), dtype=np.float64)
    with torch.no_grad():
        for j, batch in enumerate(DataLoader(DS(), batch_size=bs,
                                             collate_fn=collate,
                                             num_workers=2)):
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            logits = model(**batch)["logits"]
            p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            probs[j * bs:(j + 1) * bs] = p
    del model
    torch.cuda.empty_cache()
    return probs


# --------------------------------------------------------------------------
# Bootstrap (M2 v2 fix — 2026-12-07)
# --------------------------------------------------------------------------
def _ensure_bitsandbytes() -> None:
    """The Kaggle kernel image does not ship bitsandbytes: v1 died at the
    startup self-check (~35 s, ModuleNotFoundError, 07:30 WIB). With
    internet ON for this kernel, pip-install it BEFORE anything imports
    it (self-check and load_base() both import lazily). Fails loudly if
    the install fails or the package is still not importable after it."""
    try:
        import bitsandbytes  # noqa: F401
        print(f"[bootstrap] bitsandbytes already present == "
              f"{getattr(bitsandbytes, '__version__', '?')}")
        return
    except ImportError:
        pass
    print("[bootstrap] bitsandbytes missing — pip installing "
          "bitsandbytes>=0.44 ...")
    rc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet",
         "bitsandbytes>=0.44"],
        check=False,
    ).returncode
    if rc != 0:
        raise RuntimeError(
            f"bootstrap FAILED: pip install bitsandbytes exited {rc}")
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "bootstrap FAILED: bitsandbytes still not importable after "
            f"pip install: {e}")
    print(f"[bootstrap] bitsandbytes installed == {bitsandbytes.__version__}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    global _TOKENIZER
    t0 = time.time()
    set_seed(SEED)
    _ensure_bitsandbytes()
    import torch
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "GPU required — enable GPU in kernel settings"
    print(f"[env] GPUs: {torch.cuda.device_count()} x "
          f"{torch.cuda.get_device_name(0)}")
    for pkg in ("transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            mod = __import__(pkg)
            print(f"[env] {pkg} == {getattr(mod, '__version__', '?')}")
        except Exception as e:
            raise RuntimeError(f"required package missing: {pkg}: {e}")

    working = Path(CFG["working"])
    working.mkdir(parents=True, exist_ok=True)
    summary: dict = {"config": {k: v for k, v in CFG.items()},
                     "member": "qwen3_lora"}

    # ---- inputs ------------------------------------------------------------
    train_csv = find_one(["/kaggle/input/**/name-that-llm/train.csv",
                          "/kaggle/input/**/train.csv"], "competition train.csv")
    train = pd.read_csv(train_csv)
    assert sorted(train["model"].unique()) == LABELS, \
        "train.csv label set != expected 18 labels"
    print(f"[data] train: {len(train):,} rows, "
          f"{train['prompt_id'].nunique()} prompts")

    base_model = find_base_model()
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    _TOKENIZER = tokenizer
    pad_id = tokenizer.pad_token_id
    print(f"[env] tokenizer pad_token_id={pad_id}")

    # ---- stage 1: pool LoRA fine-tune --------------------------------------
    skip_stage1 = os.environ.get("SKIP_STAGE1") == "1"
    if skip_stage1 and not CFG["init_adapter"]:
        raise SystemExit("SKIP_STAGE1=1 requires INIT_ADAPTER=<stage1 dir>")
    if CFG["init_adapter"]:
        print(f"[stage1] INIT_ADAPTER set — continuing from "
              f"{CFG['init_adapter']} (session-split resume path)")
    if skip_stage1:
        # Stage-2-only session: INIT_ADAPTER points at a finished stage-1
        # member dir (adapter + classifier_head.pt + tokenizer).
        stage1_dir = CFG["init_adapter"]
        summary["stage1_skipped"] = True
        print(f"[stage1] SKIPPED — using existing member at {stage1_dir}")
    elif CFG["stage1_rows"] == -1 and not CFG["init_adapter"]:
        # v4 path: NO pool stage 1 (token budget — see header note).
        # Build a FRESH classifier (new LoRA adapter + new head) and save
        # it as the "stage-1" member dir, so every downstream consumer
        # (fold models, final model) runs unchanged: they load this
        # adapter + head and fine-tune on train.csv folds only.
        stage1_dir = str(working / "qwen3_lora_stage1")
        fresh = build_classifier(base_model, adapter_dir="",
                                 for_training=True)
        fresh.backbone.print_trainable_parameters()
        save_member(fresh, stage1_dir, tokenizer)
        del fresh
        torch.cuda.empty_cache()
        summary["stage1_skipped"] = True
        summary["stage1_rows"] = 0
        summary["stage1_seconds"] = round(time.time() - t0, 1)
        print(f"[stage1] SKIPPED (v4 fresh init) — untrained adapter + "
              f"head saved -> {stage1_dir}")
    else:
        stage1_dir = str(working / "qwen3_lora_stage1")
        pool = load_pool()
        # deterministic shuffle, then optional row cap, then optional shard
        pool = pool.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        if CFG["stage1_rows"] > 0:
            # stratified subset: keep the pool's label proportions
            pool = (pool.groupby("model", group_keys=False)
                        .apply(lambda g: g.sample(
                            n=max(1, int(round(CFG["stage1_rows"]
                                               * len(g) / len(pool)))),
                            random_state=SEED))
                        .sample(frac=1.0, random_state=SEED)
                        .reset_index(drop=True))
            print(f"[data] stage-1 rows capped (stratified): {len(pool):,}")
        if CFG["shard_count"] > 1:
            shards = np.array_split(np.arange(len(pool)), CFG["shard_count"])
            pool = pool.iloc[shards[CFG["shard_index"]]].reset_index(drop=True)
            print(f"[data] stage-1 shard {CFG['shard_index']}/"
                  f"{CFG['shard_count']}: {len(pool):,} rows")

        pool_ds = build_dataset(pool, tokenizer, CFG["max_len"])
        model = build_classifier(base_model,
                                 adapter_dir=CFG["init_adapter"] or "",
                                 for_training=True)
        model.backbone.print_trainable_parameters()
        trainer = make_trainer(
            model, pool_ds,
            lr=CFG["stage1_lr"], epochs=CFG["stage1_epochs"],
            bs=CFG["per_device_bs"], accum=CFG["grad_accum"],
            class_weights=class_weights_for(pool),
            output_dir="/tmp/stage1", pad_token_id=pad_id,
            save_adapter_dir=str(working / "qwen3_lora_stage1"))
        trainer.train()
        save_member(model, stage1_dir, tokenizer)
        del model, trainer
        torch.cuda.empty_cache()
        summary["stage1_seconds"] = round(time.time() - t0, 1)
        summary["stage1_rows"] = int(len(pool))
        print(f"[stage1] done in {summary['stage1_seconds']:.0f}s "
              f"-> {stage1_dir}")

    # ---- stage 2: honest k=2 OOF via GroupKFold on prompt_id ----------------
    train = train.reset_index(drop=True)
    y = np.array([LABEL2ID[m] for m in train["model"]])
    groups = train["prompt_id"].values
    oof_probs = np.zeros((len(train), len(LABELS)), dtype=np.float64)

    gkf = GroupKFold(n_splits=CFG["n_splits"])
    rng = np.random.RandomState(SEED)
    # NOTE: GroupKFold is deterministic and train.csv rows are ordered by
    # prompt, so shuffle row order first (groups stay intact) before splitting.
    perm = rng.permutation(len(train))
    train_s = train.iloc[perm].reset_index(drop=True)
    y_s = y[perm]
    groups_s = groups[perm]
    splits = list(gkf.split(train_s, y_s, groups_s))
    oof_s = np.zeros_like(oof_probs)

    for fold, (tr_idx, va_idx) in enumerate(splits):
        tf = train_s.iloc[tr_idx]
        vf = train_s.iloc[va_idx]
        fold_ds = build_dataset(tf, tokenizer, CFG["max_len"])
        fmodel = build_classifier(base_model, adapter_dir=stage1_dir,
                                  for_training=True)
        # fold model continues from the stage-1 HEAD as well
        head = torch.load(Path(stage1_dir) / "classifier_head.pt",
                          map_location="cpu")
        fmodel.classifier.load_state_dict(head)
        ftrainer = make_trainer(fmodel, fold_ds,
                                lr=CFG["stage2_lr"],
                                epochs=CFG["stage2_epochs"],
                                bs=CFG["stage2_bs"], accum=CFG["grad_accum"],
                                class_weights=class_weights_for(tf),
                                output_dir=f"/tmp/fold{fold}",
                                pad_token_id=pad_id)
        ftrainer.train()
        fold_dir = f"/tmp/fold{fold}_member"
        save_member(fmodel, fold_dir, tokenizer)
        del fmodel, ftrainer
        torch.cuda.empty_cache()
        oof_s[va_idx] = predict_probs(base_model, fold_dir, vf, tokenizer,
                                      CFG["max_len"])
        shutil.rmtree(fold_dir, ignore_errors=True)
        shutil.rmtree(f"/tmp/fold{fold}", ignore_errors=True)
        print(f"[oof] fold {fold} done")

    # un-permute back to original train order
    oof_probs[perm] = oof_s
    pred = oof_probs.argmax(axis=1)
    plain_oof = balanced_accuracy_score(y, pred)

    # k=2-subsampled OOF: per prompt, sample <=2 passages; average over reps.
    prompt_to_rows: dict[str, list[int]] = {}
    for i, p in enumerate(groups):
        prompt_to_rows.setdefault(p, []).append(i)
    k2_scores = []
    rng2 = np.random.RandomState(SEED + 1)
    for _ in range(CFG["k2_reps"]):
        idx = []
        for rows in prompt_to_rows.values():
            rows = np.array(rows)
            idx.extend(rng2.choice(rows, size=min(2, len(rows)),
                                   replace=False).tolist())
        idx = np.array(sorted(idx))
        k2_scores.append(balanced_accuracy_score(y[idx], pred[idx]))
    k2_mean, k2_std = float(np.mean(k2_scores)), float(np.std(k2_scores))

    summary["oof_plain_balanced_accuracy"] = round(float(plain_oof), 4)
    summary["oof_k2_balanced_accuracy_mean"] = round(k2_mean, 4)
    summary["oof_k2_balanced_accuracy_std"] = round(k2_std, 4)
    print(f"OOF_PLAIN_BALANCED_ACCURACY = {plain_oof:.4f}  (reference only)")
    print(f"K2_OOF_BALANCED_ACCURACY = {k2_mean:.4f} +- {k2_std:.4f}  "
          f"<-- decision metric")

    # Diagnostic only (Boesen lineage): prompt-centered log-probs.
    # The npz ships RAW probs; fusion decides if centering is ever used.
    eps = 1e-12
    logp = np.log(np.clip(oof_probs, eps, 1.0))
    logp_c = logp.copy()
    for rows in prompt_to_rows.values():
        logp_c[rows] = logp[rows] - logp[rows].mean(axis=0, keepdims=True)
    pred_c = logp_c.argmax(axis=1)
    plain_c = balanced_accuracy_score(y, pred_c)
    k2_c = []
    rng3 = np.random.RandomState(SEED + 1)
    for _ in range(CFG["k2_reps"]):
        idx = []
        for rows in prompt_to_rows.values():
            rows = np.array(rows)
            idx.extend(rng3.choice(rows, size=min(2, len(rows)),
                                   replace=False).tolist())
        idx = np.array(sorted(idx))
        k2_c.append(balanced_accuracy_score(y[idx], pred_c[idx]))
    summary["oof_plain_centered_balanced_accuracy"] = round(float(plain_c), 4)
    summary["oof_k2_centered_balanced_accuracy_mean"] = round(
        float(np.mean(k2_c)), 4)
    print(f"[diag] prompt-centered: plain = {plain_c:.4f}, "
          f"k2 = {np.mean(k2_c):.4f}  (diagnostic only, probs ship raw)")

    np.savez_compressed(working / "oof_qwen3_lora.npz",
                        ids=train["id"].values, y_true=y, probs=oof_probs,
                        labels=np.array(LABELS))

    # v4 insurance: write the summary (with the K2 OOF) BEFORE the final
    # model trains. Files in /kaggle/working survive a Kaggle 12 h
    # cancellation (M1 v2 precedent), so the decision metric is
    # recoverable even if the final training is cut off; the summary is
    # rewritten with total_seconds once the final model is saved.
    summary["oof_seconds"] = round(time.time() - t0, 1)
    summary["final_pending"] = True
    (working / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("[save] oof_qwen3_lora.npz + training_summary.json written "
          "(pre-final; final model training follows)")

    # ---- stage 2: final model on all of train.csv ---------------------------
    full_ds = build_dataset(train, tokenizer, CFG["max_len"])
    final_model = build_classifier(base_model, adapter_dir=stage1_dir,
                                   for_training=True)
    head = torch.load(Path(stage1_dir) / "classifier_head.pt",
                      map_location="cpu")
    final_model.classifier.load_state_dict(head)
    final_trainer = make_trainer(final_model, full_ds,
                                 lr=CFG["stage2_lr"],
                                 epochs=CFG["stage2_epochs"],
                                 bs=CFG["stage2_bs"], accum=CFG["grad_accum"],
                                 class_weights=class_weights_for(train),
                                 output_dir="/tmp/final", pad_token_id=pad_id)
    final_trainer.train()
    final_dir = str(working / "qwen3_lora_stage2_final")
    save_member(final_model, final_dir, tokenizer)
    (Path(final_dir) / "label_map.json").write_text(json.dumps(
        {"labels": LABELS, "label2id": LABEL2ID}, indent=2))
    del final_model, final_trainer
    torch.cuda.empty_cache()

    summary["final_pending"] = False
    summary["total_seconds"] = round(time.time() - t0, 1)
    (working / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] total {summary['total_seconds']:.0f}s; final model -> {final_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
