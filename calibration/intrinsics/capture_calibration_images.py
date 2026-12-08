"""步骤 3A：从摄像头采集棋盘格原图；标定计算在另一个脚本中完成。"""

from datetime import datetime
from pathlib import Path
import sys

import cv2


# ===== 1. 棋盘格、摄像头与保存位置 =====
# 10 × 7 个方格对应 9 × 6 个内部角点；只有完整识别时才允许保存。
CHESSBOARD_SIZE = (9, 6)
MIN_IMAGES = 15
CAMERA_ID = 0
# 以下是向摄像头请求的格式；设备不一定会完全采用，实际尺寸以读取的帧为准。
REQUESTED_WIDTH = 1280
REQUESTED_HEIGHT = 720
REQUESTED_FPS = 30
PROJECT_DIR = Path(__file__).resolve().parent


def open_camera():
    """打开摄像头并请求 MJPG、1280×720、30 FPS。"""
    # ===== 2. 按操作系统选择视频后端 =====
    # 图片中的 V4L2 用于 Linux；Windows 对应使用 DirectShow。
    if sys.platform == "win32":
        backend = cv2.CAP_DSHOW
        backend_name = "DirectShow"
    elif sys.platform.startswith("linux"):
        backend = cv2.CAP_V4L2
        backend_name = "V4L2"
    else:
        backend = cv2.CAP_ANY
        backend_name = "automatic"

    # 指定后端打不开时，再试 OpenCV 默认后端。
    cap = cv2.VideoCapture(CAMERA_ID, backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        cap.release()
        print(f"{backend_name} 打开失败，尝试 OpenCV 默认后端。")
        cap = cv2.VideoCapture(CAMERA_ID)
        backend_name = "automatic"
    print(f"Camera ID={CAMERA_ID} | backend={backend_name} | isOpened={cap.isOpened()}")
    if cap.isOpened():
        # ===== 3. 设置图中要求的相机参数 =====
        # set() 只是请求；实际分辨率将在首帧读取后确认。
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUESTED_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUESTED_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, REQUESTED_FPS)
        print(f"请求：MJPG, {REQUESTED_WIDTH} x {REQUESTED_HEIGHT}, {REQUESTED_FPS} FPS")
    return cap


def main():
    """预览画面，逐张保存完整检测到棋盘格的原图。"""
    print(f"Python: {sys.version.split()[0]} | {sys.executable}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"棋盘格内部角点：{CHESSBOARD_SIZE}；至少保存 {MIN_IMAGES} 张不同视角。")

    # ===== 4. 为本次采集准备独立目录和角点检测参数 =====
    # 每次运行使用新 session，避免不同批次照片混在一起。
    session_name = datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
    image_dir = PROJECT_DIR / "calibration_images" / session_name
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    expected_corners = CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1]
    image_size = None
    saved_count = 0

    cap = open_camera()
    try:
        if not cap.isOpened():
            print("错误：摄像头未打开。请检查设备连接或其他应用占用情况。")
            return 1

        # ===== 5. 逐帧读取，核对实际分辨率 =====
        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                print(f"读取失败：isOpened={cap.isOpened()}, ret={ret}, frame is None={frame is None}")
                return 1

            current_size = (frame.shape[1], frame.shape[0])
            if image_size is None:
                image_size = current_size
                print(f"实际分辨率：{image_size[0]} x {image_size[1]}")
                if image_size != (REQUESTED_WIDTH, REQUESTED_HEIGHT):
                    print("注意：摄像头未采用请求的分辨率；后续应按实际分辨率使用标定结果。")
                print("S：保存原图；C：至少 15 张后完成采集；Q/ESC：退出。")
                print("建议采集 20～30 张，覆盖中央、边缘、四角、远近和不同倾角。")
            elif current_size != image_size:
                print(f"错误：分辨率由 {image_size} 变为 {current_size}，停止采集。")
                return 1

            # ===== 6. 查找全部内部角点，并在预览副本中画出识别结果 =====
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, flags=flags)
            found = bool(found and corners is not None and len(corners) == expected_corners)
            preview = frame.copy()
            if found:
                refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                cv2.drawChessboardCorners(preview, CHESSBOARD_SIZE, refined, True)

            # 提示当前帧能否保存，以及本次已保存的有效照片数量。
            cv2.putText(
                preview, f"Corners: {'YES' if found else 'NO'} | Valid images: {saved_count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
            )
            cv2.putText(
                preview, "S: save  C: finish (min 15)  Q/ESC: quit",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
            )
            cv2.imshow("Collect Calibration Images", preview)
            key = cv2.waitKey(1) & 0xFF

            # ===== 7. 按 S：只保存完整识别到棋盘格的无覆盖层原图 =====
            if key in (ord("s"), ord("S")):
                if not found:
                    print("未检测到完整棋盘格，本帧未保存。")
                    continue
                image_path = image_dir / f"calibration_{saved_count + 1:03d}.png"
                try:
                    ok, encoded = cv2.imencode(".png", frame)
                    if not ok:
                        print("原图编码失败，本帧未保存。")
                        continue
                    image_dir.mkdir(parents=True, exist_ok=True)
                    image_path.write_bytes(encoded.tobytes())  # 支持中文目录名。
                except (OSError, cv2.error) as exc:
                    print(f"原图保存失败：{exc}")
                    continue
                saved_count += 1
                print(f"已保存 {saved_count} 张：{image_path}")

            # ===== 8. 按 C：达到 15 张后结束采集，交给离线标定脚本 =====
            elif key in (ord("c"), ord("C")):
                if saved_count < MIN_IMAGES:
                    print(f"目前只有 {saved_count} 张；请至少保存 {MIN_IMAGES} 张有效照片。")
                    continue
                print(f"采集完成：{saved_count} 张，目录：{image_dir}")
                print("下一步运行 calibrate_camera_from_images.py 读取照片并标定。")
                return 0
            # ===== 9. 按 Q/ESC：直接退出，已保存的原图仍保留 =====
            elif key in (ord("q"), ord("Q"), 27):
                print(f"已退出；保存的 {saved_count} 张原图保留在 {image_dir}。")
                return 0
    finally:
        # ===== 10. 不论成功还是出错，都释放摄像头并关闭预览窗口 =====
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
