"""Обучение модели."""
from __future__ import annotations

import json
from pathlib import Path

from .data import build_dataset, check_masks, find_pairs, split_pairs


def plot_history(history: dict, path) -> None:
    """Сохраняет графики loss / dice / mean IoU (train и val)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("loss", "Loss"), ("dice_coef", "Dice"), ("mean_iou", "Mean IoU")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    for ax, (key, title) in zip(axes, metrics):
        if key in history:
            ax.plot(history[key], label="train")
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label="val")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_train(args) -> None:
    import keras

    from .losses import dice_ce_loss, dice_coef
    from .model import build_unet

    keras.utils.set_random_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    size = (args.size, args.size)

    pairs = find_pairs(args.images, args.masks)
    values = check_masks(pairs, args.num_classes, args.binarize)
    print(f"Пар изображение–маска: {len(pairs)}; значения в масках: {values}")

    train_pairs, val_pairs = split_pairs(pairs, args.val_split, args.seed)
    print(f"train: {len(train_pairs)}, val: {len(val_pairs)}")
    (out / "split.json").write_text(
        json.dumps({"train": [p[0].name for p in train_pairs],
                    "val": [p[0].name for p in val_pairs]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    common = dict(size=size, num_classes=args.num_classes, batch_size=args.batch_size,
                  binarize=args.binarize, seed=args.seed)
    train_ds = build_dataset(train_pairs, training=True, **common)
    val_ds = build_dataset(val_pairs, training=False, **common)

    model = build_unet(args.num_classes, size)
    model.compile(
        optimizer=keras.optimizers.Adam(args.lr),
        loss=dice_ce_loss,
        metrics=[dice_coef, keras.metrics.OneHotMeanIoU(num_classes=args.num_classes, name="mean_iou")],
    )

    best_path = out / "best.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_mean_iou", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_mean_iou", mode="max", patience=args.patience,
                                      restore_best_weights=True),
        keras.callbacks.CSVLogger(out / "history.csv"),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    plot_history(history.history, out / "curves.png")
    (out / "config.json").write_text(
        json.dumps({"num_classes": args.num_classes, "size": args.size, "binarize": args.binarize,
                    "seed": args.seed}, indent=2),
        encoding="utf-8",
    )
    results = model.evaluate(val_ds, return_dict=True, verbose=0)
    print("Метрики на val (лучшие веса):", {k: round(float(v), 4) for k, v in results.items()})
    print(f"Лучшая модель: {best_path}")
