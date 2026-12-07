r"""بيجهّز كل الموديلات جوه فولدر models (مرة واحدة).
    python setup_models.py
    python setup_models.py --from C:\Users\Ziad\Downloads\faces     (ينسخ الموديلات الجاهزة من هناك)"""
import argparse
from pathlib import Path

from monitor import config as cfg
from monitor import model_files as mf


def first_ok(fns):
    err = None
    for fn in fns:
        try:
            return fn()
        except Exception as e:           # ننتقل للاسم اللي بعده
            err = e
    raise err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", help="فولدر فيه موديلات جاهزة ننسخ منه")
    args = ap.parse_args()

    if args.src:
        print("اتنسخ:", mf.import_from(args.src) or "مفيش جديد")

    items = [
        ("SCRFD (كشف الوجوه)", [mf.ensure_scrfd]),
        ("HSEmotion (التعبيرات)", [lambda: mf.ensure_emotion(cfg.EMOTION_MODEL)]),
        ("FaceLandmarker (نعاس/تثاؤب)", [mf.ensure_landmarker]),
        ("YOLO الموبايل", [lambda n=n: mf.ensure_yolo(n) for n in cfg.PHONE_MODELS]),
        ("YOLO pose (المعاصم)", [lambda n=n: mf.ensure_yolo(n) for n in cfg.POSE_MODELS]),
    ]
    ok_all = True
    for title, fns in items:
        try:
            path = Path(first_ok(fns))
            print(f"[OK]   {title}: {path}")
        except Exception as e:
            ok_all = False
            print(f"[FAIL] {title}: {e}")
    print("\nكله جاهز." if ok_all else "\nفي موديلات ناقصة (فوق). أصلحها أو انسخها يدوي لفولدر models.")


if __name__ == "__main__":
    main()
