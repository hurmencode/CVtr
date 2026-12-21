"""Командная строка: python -m cvtr {train,predict,video,webcam} ..."""
from __future__ import annotations

import argparse
import sys


def _class_names(value):
    return [n.strip() for n in value.split(",")] if value else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cvtr", description="Сегментация железнодорожных сцен (U-Net)")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="обучить модель")
    t.add_argument("--images", required=True, help="папка с изображениями")
    t.add_argument("--masks", required=True, help="папка с масками (PNG, индексы классов)")
    t.add_argument("--out", default="runs/exp1", help="куда сохранить модель и графики")
    t.add_argument("--num-classes", type=int, default=2, help="число классов, включая фон")
    t.add_argument("--binarize", action="store_true", help="маски 0/255 -> 0/1")
    t.add_argument("--size", type=int, default=256, help="сторона входа (кратна 128)")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--val-split", type=float, default=0.15)
    t.add_argument("--patience", type=int, default=8, help="early stopping, эпох")
    t.add_argument("--seed", type=int, default=42)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="путь к .keras модели")
    common.add_argument("--class-names", help="имена классов через запятую (ASCII), начиная с фона")
    common.add_argument("--alpha", type=float, default=0.5, help="прозрачность маски")

    p = sub.add_parser("predict", parents=[common], help="сегментировать изображение")
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="result.png")
    p.add_argument("--compare", action="store_true", help="оригинал и результат рядом")

    v = sub.add_parser("video", parents=[common], help="сегментировать видеофайл")
    v.add_argument("--input", required=True)
    v.add_argument("--out", default="segmented.mp4")
    v.add_argument("--frame-skip", type=int, default=1, help="обрабатывать каждый N-й кадр")

    w = sub.add_parser("webcam", parents=[common], help="сегментация с камеры (q — выход, s — снимок)")
    w.add_argument("--camera", type=int, default=0)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "train":
        from .train import run_train

        run_train(args)
        return 0

    from .infer import Segmenter, process_video, run_webcam, segment_image

    try:
        seg = Segmenter(args.model)
        names = _class_names(args.class_names)
        if args.command == "predict":
            path = segment_image(seg, args.image, args.out, names, args.alpha, args.compare)
            print(f"Сохранено: {path}")
        elif args.command == "video":
            path, n = process_video(seg, args.input, args.out, args.frame_skip, names, args.alpha)
            print(f"Сохранено: {path} ({n} кадров)")
        else:
            run_webcam(seg, args.camera, names, args.alpha)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
