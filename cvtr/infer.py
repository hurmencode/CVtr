"""Инференс: одно изображение, видеофайл, веб-камера."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .viz import add_legend, default_class_names, get_palette, overlay


class Segmenter:
    """Обёртка над обученной моделью: RGB-кадр -> карта классов (H, W) в исходном разрешении."""

    def __init__(self, model_path):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Файл модели не найден: {model_path}")
        import keras

        # compile=False: для инференса кастомные loss/метрики не нужны
        self.model = keras.models.load_model(model_path, compile=False)
        height, width = self.model.input_shape[1:3]
        self.input_size = (width, height)  # порядок cv2: (w, h)
        self.num_classes = int(self.model.output_shape[-1])

    def predict(self, image_rgb: np.ndarray) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        x = cv2.resize(image_rgb, self.input_size, interpolation=cv2.INTER_LINEAR)
        x = x.astype(np.float32) / 255.0
        probs = np.asarray(self.model(x[None], training=False))[0]
        # интерполируем вероятности, а не индексы — границы получаются гладкими
        probs = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR)
        return probs.argmax(axis=-1).astype(np.uint8)


def render(segmenter, frame_rgb, class_names, palette, alpha=0.5, legend=True):
    class_map = segmenter.predict(frame_rgb)
    out = overlay(frame_rgb, class_map, palette, alpha)
    return add_legend(out, class_names, palette) if legend else out


def _prepare(segmenter, class_names):
    names = class_names or default_class_names(segmenter.num_classes)
    if len(names) != segmenter.num_classes:
        raise ValueError(f"Имён классов {len(names)}, а в модели {segmenter.num_classes}")
    return names, get_palette(segmenter.num_classes)


def segment_image(segmenter, image_path, output_path, class_names=None, alpha=0.5, compare=False):
    """Сохраняет результат (оверлей + легенда) в файл; compare=True — рядом с оригиналом."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    names, palette = _prepare(segmenter, class_names)
    result = render(segmenter, rgb, names, palette, alpha)
    if compare:
        original = add_legend(rgb, [], palette)  # та же высота, что у результата
        result = np.hstack([original, result])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    return output_path


def process_video(segmenter, input_path, output_path, frame_skip=1, class_names=None,
                  alpha=0.5, legend=True, log=print):
    """Обрабатывает видео. Размер выходного кадра берётся из первого результата,
    поэтому легенда не ломает запись (OpenCV молча отбрасывает кадры другого размера)."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {input_path}")
    names, palette = _prepare(segmenter, class_names)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_path = Path(output_path)
    if out_path.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
        out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer, index, written = None, 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % frame_skip == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = render(segmenter, rgb, names, palette, alpha, legend)
                if writer is None:
                    h, w = result.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             max(1.0, fps / frame_skip), (w, h))
                    if not writer.isOpened():
                        raise RuntimeError(f"Не удалось создать видеофайл: {out_path}")
                writer.write(cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
                written += 1
                if log and written % 25 == 0:
                    suffix = f"/{total // frame_skip}" if total > 0 else ""
                    log(f"обработано кадров: {written}{suffix}")
            index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if written == 0:
        raise RuntimeError("В видео не найдено ни одного кадра")
    return out_path, written


def run_webcam(segmenter, camera_id=0, class_names=None, alpha=0.5):
    """Сегментация с камеры. q — выход, s — сохранить кадр. FPS измеряется по факту."""
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть камеру {camera_id}")
    names, palette = _prepare(segmenter, class_names)
    fps, saved = 0.0, 0
    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            shown = cv2.cvtColor(render(segmenter, rgb, names, palette, alpha), cv2.COLOR_RGB2BGR)
            dt = time.perf_counter() - t0
            fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt  # сглаживание
            cv2.putText(shown, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("CVtr", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                cv2.imwrite(f"frame_{saved:04d}.png", shown)
                saved += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
