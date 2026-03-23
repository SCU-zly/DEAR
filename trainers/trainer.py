import os
import time
import torch
import torch.nn as nn
from contextlib import nullcontext


class DEARTrainer:
    """Training loop for DEAR model (supports DDP).

    Since Llama-2 is loaded in fp16, its LoRA gradients are also fp16.
    GradScaler does not support fp16 gradients, so we use autocast only
    (no GradScaler) and do manual gradient clipping.
    """

    def __init__(self, model, train_loader, val_loader, cfg,
                 is_main=True, train_sampler=None):
        self.model = model
        self.cfg = cfg
        self.is_main = is_main
        self.train_sampler = train_sampler
        tcfg = cfg["training"]

        self.epochs = tcfg["epochs"]
        self.grad_accum_steps = tcfg["grad_accum_steps"]
        self.fp16 = tcfg["fp16"]
        self.output_dir = tcfg["output_dir"]
        self.save_every = tcfg["save_every_n_epochs"]
        self.eval_every = tcfg["eval_every_n_epochs"]

        if is_main:
            os.makedirs(self.output_dir, exist_ok=True)

        self.train_loader = train_loader
        self.val_loader = val_loader

        # Optimizer: different lr for LLM vs. other modules
        raw_model = model.module if hasattr(model, "module") else model
        llm_params = list(raw_model.llm.parameters())
        llm_param_ids = set(id(p) for p in llm_params)
        other_params = [p for p in raw_model.parameters()
                        if id(p) not in llm_param_ids and p.requires_grad]
        llm_trainable = [p for p in llm_params if p.requires_grad]

        self.optimizer = torch.optim.AdamW([
            {"params": other_params, "lr": tcfg["lr"]},
            {"params": llm_trainable, "lr": tcfg["lr"] * 0.1},
        ], weight_decay=tcfg["weight_decay"])

        total_steps = len(self.train_loader) * self.epochs // self.grad_accum_steps
        warmup_steps = int(total_steps * tcfg["warmup_ratio"])
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=[tcfg["lr"], tcfg["lr"] * 0.1],
            total_steps=max(total_steps, 1),
            pct_start=warmup_steps / max(total_steps, 1),
            anneal_strategy="cos",
        )

        self.global_step = 0

        # Use bf16 autocast (RTX 4090 / A100 / H100 native support).
        # bf16 has same exponent range as fp32 -> no overflow -> no NaN.
        self.amp_ctx = (
            torch.cuda.amp.autocast(dtype=torch.bfloat16)
            if self.fp16 and torch.cuda.is_bf16_supported()
            else nullcontext()
        )

    def _log(self, msg):
        if self.is_main:
            print(msg, flush=True)

    def train(self):
        device = next(self.model.parameters()).device
        self.model.train()

        for epoch in range(self.epochs):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            epoch_loss = 0.0
            step_count = 0
            t0 = time.time()

            for step, batch in enumerate(self.train_loader):
                batch["volume"] = batch["volume"].to(device)
                if "input_ids" in batch:
                    batch["input_ids"] = batch["input_ids"].to(device)
                    batch["attention_mask"] = batch["attention_mask"].to(device)

                with self.amp_ctx:
                    loss = self.model(batch)
                    loss = loss / self.grad_accum_steps

                # NaN guard: skip this batch if loss is NaN
                if torch.isnan(loss):
                    self._log(f"  WARNING: NaN loss at step {step}, skipping batch")
                    self.optimizer.zero_grad()
                    continue

                loss.backward()

                if (step + 1) % self.grad_accum_steps == 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.scheduler.step()
                    self.global_step += 1

                epoch_loss += loss.item() * self.grad_accum_steps
                step_count += 1

                if step % 50 == 0:
                    avg = epoch_loss / step_count
                    lr = self.optimizer.param_groups[0]["lr"]
                    self._log(
                        f"  [Epoch {epoch+1}/{self.epochs}] "
                        f"Step {step}/{len(self.train_loader)} "
                        f"Loss={avg:.4f} LR={lr:.2e}"
                    )

            elapsed = time.time() - t0
            avg_loss = epoch_loss / max(step_count, 1)
            self._log(
                f"Epoch {epoch+1}/{self.epochs} done. "
                f"Loss={avg_loss:.4f} Time={elapsed:.1f}s"
            )

            # Validation
            if self.val_loader and (epoch + 1) % self.eval_every == 0:
                val_loss = self.validate()
                self._log(f"  Val Loss={val_loss:.4f}")

            # Save checkpoint (main process only)
            if self.is_main and (epoch + 1) % self.save_every == 0:
                self.save_checkpoint(epoch + 1)

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        device = next(self.model.parameters()).device
        total_loss = 0.0
        count = 0
        for batch in self.val_loader:
            batch["volume"] = batch["volume"].to(device)
            if "input_ids" in batch:
                batch["input_ids"] = batch["input_ids"].to(device)
                batch["attention_mask"] = batch["attention_mask"].to(device)
            with self.amp_ctx:
                loss = self.model(batch)
            total_loss += loss.item()
            count += 1
        self.model.train()
        return total_loss / max(count, 1)

    def save_checkpoint(self, epoch):
        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        path = os.path.join(self.output_dir, f"checkpoint_epoch{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)
        self._log(f"  Saved checkpoint: {path}")
