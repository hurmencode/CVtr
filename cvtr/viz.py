"""Визуализация: палитра, наложение маски, легенда. Без TensorFlow, всё в RGB."""
from __future__ import annotations

import cv2
import numpy as np

# RGB. Класс 0 — фон, он на оверлее не закрашивается.
_BASE_PALETTE = [
    (0, 0, 0),
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
]


def get_palette(num_classes: int) -> list[tuple[int, int, int]]:
    """Палитра на num_classes классов; при нехватке цветов добавляются детерминированные."""
    palette = list(_BASE_PALETTE[:num_classes])
    rng = np.random.RandomState(0)
    while len(palette) < num_classes:
        palette.append(tuple(int(v) for v in rng.randint(40, 255, 3)))
    return palette


def default_class_names(num_classes: int) -> list[str]:
    return ["background"] + [f"class {i}" for i in range(1, num_classes)]


def colorize(class_map: np.ndarray, palette) -> np.ndarray:
    """(H, W) индексы классов -> (H, W, 3) uint8."""
    lut = np.asarray(palette, dtype=np.uint8)
    return lut[class_map]


def overlay(image_rgb: np.ndarray, class_map: np.ndarray, palette=None, alpha: float = 0.5) -> np.ndarray:
    """Накладывает цветную маску на изображение. Фон (класс 0) остаётся нетронутым."""
    if palette is None:
        palette = get_palette(int(class_map.max()) + 1)
    color = colorize(class_map, palette)
    blended = cv2.addWeighted(image_rgb, 1.0 - alpha, color, alpha, 0)
    out = image_rgb.copy()
    foreground = class_map > 0
    out[foreground] = blended[foreground]
    return out


def add_legend(image_rgb: np.ndarray, class_names, palette) -> np.ndarray:
    """Добавляет под изображением полосу с легендой (имена — только ASCII: ограничение cv2.putText)."""
    h, w = image_rgb.shape[:2]
    legend = np.full((40, w, 3), 40, dtype=np.uint8)
    items = list(range(1, len(class_names)))
    if items:
        step = w // len(items)
        for k, cls in enumerate(items):
            x = k * step + 10
            cv2.rectangle(legend, (x, 10), (x + 20, 30), tuple(int(c) for c in palette[cls]), -1)
            cv2.putText(legend, str(class_names[cls]), (x + 28, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([image_rgb, legend])
