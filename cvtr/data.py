"""Данные: поиск пар «изображение – маска», разбиение train/val и tf.data-пайплайн.

Формат данных
-------------
* изображения: jpg / jpeg / png / bmp;
* маски: одноканальные PNG, значение пикселя = индекс класса (0 .. num_classes-1),
  имя файла маски совпадает с именем изображения (``img_001.jpg`` -> ``img_001.png``).

Функции без TensorFlow (``find_pairs``, ``split_pairs``, ``check_masks``) можно
использовать и тестировать отдельно; TensorFlow импортируется только в ``build_dataset``.
"""
from __future__ import annotations

import random
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_pairs(images_dir, masks_dir) -> list[tuple[Path, Path]]:
    """Сопоставляет изображения и маски по имени файла (без расширения).

    Возвращает список пар, отсортированный по имени. Изображения без маски
    пропускаются с предупреждением.
    """
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)
    for d in (images_dir, masks_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Папка не найдена: {d}")

    masks = {p.stem: p for p in masks_dir.iterdir() if p.suffix.lower() == ".png"}

    pairs, missing = [], []
    for img in sorted(images_dir.iterdir()):
        if img.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        mask = masks.get(img.stem)
        if mask is None:
            missing.append(img.name)
        else:
            pairs.append((img, mask))

    if missing:
        warnings.warn(f"{len(missing)} изображений без маски пропущено (например, {missing[0]})")
    if not pairs:
        raise FileNotFoundError(f"Не найдено ни одной пары изображение–маска в {images_dir} и {masks_dir}")
    return pairs


def split_pairs(pairs, val_split: float = 0.15, seed: int = 42):
    """Делит пары на train и val **по файлам**, чтобы val не пересекался с train."""
    if len(pairs) < 2:
        raise ValueError("Для разбиения нужно минимум 2 пары")
    if not 0 < val_split < 1:
        raise ValueError("val_split должен быть в интервале (0, 1)")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    n_val = min(len(shuffled) - 1, max(1, round(len(shuffled) * val_split)))
    return shuffled[n_val:], shuffled[:n_val]


def check_masks(pairs, num_classes: int, binarize: bool = False, limit: int = 100) -> list[int]:
    """Быстрая проверка масок до обучения: формат и диапазон значений.

    Возвращает отсортированный список найденных значений пикселей.
    """
    found: set[int] = set()
    for _, mask_path in pairs[:limit]:
        with Image.open(mask_path) as im:
            if im.mode not in ("L", "P", "I", "I;16"):
                raise ValueError(
                    f"Маска {mask_path.name} имеет режим {im.mode}; нужен одноканальный PNG "
                    "со значениями = индексам классов"
                )
            found.update(int(v) for v in np.unique(np.asarray(im)))
    values = sorted(found)
    if not binarize and values and values[-1] >= num_classes:
        raise ValueError(
            f"В масках есть значение {values[-1]}, а num_classes={num_classes}. "
            "Если маски бинарные (0/255), добавьте --binarize; иначе проверьте num_classes."
        )
    return values


# ---------------------------------------------------------------------------
# tf.data
# ---------------------------------------------------------------------------

def _load_pair(img_path, mask_path, size, binarize):
    import tensorflow as tf

    img = tf.io.decode_image(tf.io.read_file(img_path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, size, method="bilinear")
    img = tf.cast(img, tf.float32) / 255.0

    mask = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)
    # Маски ресайзим только ближайшим соседом: иначе на границах появляются «чужие» классы.
    mask = tf.image.resize(mask, size, method="nearest")
    mask = tf.cast(mask, tf.int32)
    if binarize:
        mask = tf.cast(mask > 0, tf.int32)
    return img, mask


def _augment(img, mask, size):
    """Отражение, случайный кроп 50–100 % и лёгкая цветовая аугментация."""
    import tensorflow as tf

    flip = tf.random.uniform(()) > 0.5
    img = tf.cond(flip, lambda: tf.image.flip_left_right(img), lambda: img)
    mask = tf.cond(flip, lambda: tf.image.flip_left_right(mask), lambda: mask)

    h, w = tf.shape(img)[0], tf.shape(img)[1]
    scale = tf.random.uniform((), 0.5, 1.0)
    new_h = tf.cast(tf.cast(h, tf.float32) * scale, tf.int32)
    new_w = tf.cast(tf.cast(w, tf.float32) * scale, tf.int32)
    off_h = tf.random.uniform((), 0, h - new_h + 1, dtype=tf.int32)
    off_w = tf.random.uniform((), 0, w - new_w + 1, dtype=tf.int32)
    img = tf.image.crop_to_bounding_box(img, off_h, off_w, new_h, new_w)
    mask = tf.image.crop_to_bounding_box(mask, off_h, off_w, new_h, new_w)
    img = tf.image.resize(img, size, method="bilinear")
    mask = tf.image.resize(mask, size, method="nearest")

    # цветовые искажения — только для изображения
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    img = tf.clip_by_value(img, 0.0, 1.0)
    return img, tf.cast(mask, tf.int32)


def build_dataset(pairs, *, size, num_classes, batch_size, training,
                  binarize=False, seed=42):
    """Строит tf.data.Dataset, выдающий (изображение [0..1], one-hot маска).

    Порядок: загрузка -> cache -> shuffle -> аугментация -> batch.
    Кэш стоит **до** аугментации, поэтому случайные преобразования
    пересчитываются на каждой эпохе. Аугментация только у train.
    """
    import tensorflow as tf

    auto = tf.data.AUTOTUNE
    size = tuple(size)
    ds = tf.data.Dataset.from_tensor_slices(
        ([str(i) for i, _ in pairs], [str(m) for _, m in pairs])
    )
    ds = ds.map(lambda i, m: _load_pair(i, m, size, binarize), num_parallel_calls=auto)
    ds = ds.cache()
    if training:
        ds = ds.shuffle(len(pairs), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(lambda i, m: _augment(i, m, size), num_parallel_calls=auto)
    ds = ds.map(
        lambda i, m: (i, tf.one_hot(tf.squeeze(m, axis=-1), num_classes)),
        num_parallel_calls=auto,
    )
    return ds.batch(batch_size).prefetch(auto)
