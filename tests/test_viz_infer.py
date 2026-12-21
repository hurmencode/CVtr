import cv2
import numpy as np

from cvtr.infer import process_video, segment_image
from cvtr.viz import add_legend, get_palette, overlay


class FakeSegmenter:
    """Заглушка без TensorFlow: нижняя половина кадра — класс 1, правая четверть — класс 2."""
    num_classes = 3

    def predict(self, rgb):
        h, w = rgb.shape[:2]
        m = np.zeros((h, w), np.uint8)
        m[h // 2:] = 1
        m[:, 3 * w // 4:] = 2
        return m


def test_overlay_does_not_touch_background():
    img = np.full((10, 10, 3), 100, np.uint8)
    cls = np.zeros((10, 10), np.uint8)
    cls[5:] = 1
    out = overlay(img, cls, get_palette(2), alpha=0.5)
    assert (out[:5] == 100).all()          # фон не затемняется
    assert not (out[5:] == 100).all()      # объект закрашен


def test_overlay_uses_rgb_palette():
    img = np.zeros((4, 4, 3), np.uint8)
    cls = np.ones((4, 4), np.uint8)
    out = overlay(img, cls, [(0, 0, 0), (255, 0, 0)], alpha=1.0)
    assert tuple(out[0, 0]) == (255, 0, 0)  # красный в RGB, а не синий


def test_legend_adds_rows():
    img = np.zeros((20, 100, 3), np.uint8)
    out = add_legend(img, ["background", "track", "train"], get_palette(3))
    assert out.shape[1] == 100 and out.shape[0] > 20


def test_video_with_legend_is_actually_written(tmp_path):
    src = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(10):
        writer.write(np.full((48, 64, 3), 120, np.uint8))
    writer.release()

    out_path, written = process_video(FakeSegmenter(), src, tmp_path / "out.mp4",
                                      frame_skip=2, log=None)
    assert written == 5
    cap = cv2.VideoCapture(str(out_path))
    frames = 0
    while cap.read()[0]:
        frames += 1
    assert frames == 5                      # легенда не приводит к потере кадров
    assert cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > 48


def test_segment_image_compare(tmp_path):
    src = tmp_path / "a.png"
    cv2.imwrite(str(src), np.full((40, 60, 3), 90, np.uint8))
    out = segment_image(FakeSegmenter(), src, tmp_path / "res" / "r.png", compare=True)
    result = cv2.imread(str(out))
    assert result.shape[1] == 120           # оригинал + результат
