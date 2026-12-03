
import time
import random
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path):

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(obj, temporary_path)

    os.replace(temporary_path, path)


def run_epoch(model, loader, criterion, device,
              optimizer=None, scaler=None,
              mixed_precision=False,
              gradient_clip=1.0):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    actual = []
    predicted = []

    device_type = torch.device(device).type

    for x, y in tqdm(
        loader,
        leave=False,
        desc="Training" if training else "Validation"
    ):

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device_type,
                dtype=torch.float16,
                enabled=mixed_precision
            ):

                logits = model(x)
                loss = criterion(logits, y)

            if training:

                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    gradient_clip
                )

                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * y.size(0)
        total_samples += y.size(0)

        actual.extend(
            y.detach().cpu().tolist()
        )

        predicted.extend(
            logits.detach().argmax(dim=1).cpu().tolist()
        )

    return {
        "loss": total_loss / total_samples,

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "macro_f1": f1_score(
            actual, predicted,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),

        "neutral_f1": f1_score(
            actual, predicted,
            labels=[1],
            average="macro",
            zero_division=0
        )
    }


def train_model(model_class, model_kwargs,
                model_name, train_loader,
                val_loader, config, root,
                device, resume=True):

    set_seed(config["seed"])

    generator = torch.Generator()
    generator.manual_seed(config["seed"])

    train_loader = DataLoader(
        train_loader.dataset,
        batch_size=train_loader.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=torch.device(device).type == "cuda"
    )

    model = model_class(
        **model_kwargs
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    amp_enabled = (
        config["mixed_precision"]
        and torch.device(device).type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled
    )

    weight_dir = root / "artifacts/weights"

    latest_path = weight_dir / f"{model_name}_latest.pt"
    best_path = weight_dir / f"{model_name}_best.pt"

    history_path = (
        root / "results/training_history"
        / f"{model_name}_history.csv"
    )

    history = []
    best_f1 = -1.0
    best_epoch = 0
    wait = 0
    start_epoch = 1

    if resume and latest_path.exists():

        checkpoint = torch.load(
            latest_path,
            map_location="cpu",
            weights_only=True
        )

        if (
            checkpoint["model_kwargs"] != model_kwargs
            or checkpoint["training_config"] != config
        ):
            raise ValueError(
                "Checkpoint configuration mismatch."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        generator.set_state(
            checkpoint["generator_state"]
        )

        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_states"]
            )

        history = checkpoint["history"]

        best_f1 = checkpoint["best_f1"]
        best_epoch = checkpoint["best_epoch"]
        wait = checkpoint["wait"]

        start_epoch = checkpoint["epoch"] + 1

        print(
            f"Resuming {model_name} from epoch "
            f"{start_epoch}"
        )

    for epoch in range(
        start_epoch, config["epochs"] + 1
    ):

        if wait >= config["patience"]:
            break

        start = time.perf_counter()

        train_metrics = run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer,
            scaler=scaler,
            mixed_precision=amp_enabled,
            gradient_clip=config["gradient_clip"]
        )

        val_metrics = run_epoch(
            model, val_loader, criterion, device,
            mixed_precision=amp_enabled
        )

        elapsed = time.perf_counter() - start

        row = {
            "epoch": epoch,
            "epoch_time_seconds": elapsed
        }

        row.update({
            f"train_{k}": float(v)
            for k, v in train_metrics.items()
        })

        row.update({
            f"val_{k}": float(v)
            for k, v in val_metrics.items()
        })

        history.append(row)

        improved = (
            val_metrics["macro_f1"] > best_f1
        )

        if improved:

            best_f1 = float(
                val_metrics["macro_f1"]
            )

            best_epoch = epoch
            wait = 0

            atomic_save(
                {
                    "model_name": model_name,
                    "model_kwargs": model_kwargs,
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_macro_f1": best_f1
                },
                best_path
            )

        else:
            wait += 1

        checkpoint = {
            "model_name": model_name,
            "model_kwargs": model_kwargs,
            "training_config": config,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "generator_state": generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else []
            ),
            "history": history,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "wait": wait
        }

        atomic_save(checkpoint, latest_path)

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_metrics['macro_f1']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if improved:
            print("Best checkpoint saved.")

        if wait >= config["patience"]:
            print("Early stopping triggered.")
            break

    history_df = pd.DataFrame(history)

    history_df.to_csv(history_path, index=False)

    best_checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    model.eval()

    summary = {
        "model": model_name,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "total_training_seconds": float(
            history_df["epoch_time_seconds"].sum()
        ),
        "parameters": sum(
            p.numel() for p in model.parameters()
        )
    }

    summary_path = (
        root / "results/scalars"
        / f"{model_name}_training_summary.json"
    )

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    return model, history_df, summary
