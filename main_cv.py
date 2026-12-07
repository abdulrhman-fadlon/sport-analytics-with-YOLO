"""تشغيل محلي بنافذة (للتجربة). تشغيل:  python main_cv.py   أو   python main_cv.py 0
خروج: اضغط q"""
import sys
import time
import cv2

from monitor import config as cfg
from monitor.alerts import Beeper
from monitor.camera import LatestFrame
from monitor.draw import draw_result
from monitor.pipeline import DriverMonitor


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else cfg.CAM_SOURCE
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    cam = LatestFrame(src)
    if not cam.running:
        raise SystemExit("مش قادر يفتح الكاميرا. اتأكد من الرابط/الرقم في monitor/config.py "
                         "وإن الموبايل على نفس الواي فاي.")

    monitor = DriverMonitor()
    beeper = Beeper()
    t0, last_count, prev = time.monotonic(), 0, time.time()
    try:
        while True:
            running, frame, count = cam.read()
            if frame is None or count == last_count:
                if not running:
                    print("الكاميرا وقفت.")
                    break
                time.sleep(0.002)
                continue
            last_count = count

            result = monitor.process(frame, time.monotonic() - t0)
            if result["alerts"]["drowsy"]:
                beeper.beep()

            out = draw_result(frame, result)
            now = time.time()
            cv2.putText(out, f"FPS: {1 / max(now - prev, 1e-6):.1f}", (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            prev = now
            cv2.imshow("Driver Monitor (q to quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.release()
        monitor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
