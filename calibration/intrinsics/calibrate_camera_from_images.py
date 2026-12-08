"""步骤 3B：读取已保存的棋盘格照片，计算针孔相机内参与畸变参数。"""

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np


# ===== 1. 标定板参数与输出位置 =====
# 10 × 7 个方格对应 9 × 6 个内部角点；方格边长来自原脚本的实测值。
CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE = 19.2
SQUARE_UNIT = "mm"
MIN_IMAGES = 15
CAMERA_ID = 0
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = PROJECT_DIR / "camera_calibration.npz"


def newest_session():
    """未指定照片目录时，选择脚本同目录下最近一次采集的 session。"""
    image_root = PROJECT_DIR / "calibration_images"
    sessions = sorted(path for path in image_root.glob("session_*") if path.is_dir())
    return sessions[-1] if sessions else None


def display_path(path):
    """输出文件中优先记录相对于项目目录的照片路径。"""
    try:
        return str(path.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def main():
    """重新检测照片角点，标定并保存经过读取核验的结果。"""
    # ===== 2. 选择照片目录和输出文件 =====
    # 可传入某次 session 的路径；省略时默认使用最新的 session。
    parser = argparse.ArgumentParser(description="从已保存的棋盘格原图标定摄像头")
    parser.add_argument("image_dir", nargs="?", type=Path,
                        help="照片目录；省略时使用 calibration_images 下最新的 session")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE,
                        help="输出 npz 文件；默认写入脚本同目录的 camera_calibration.npz")
    args = parser.parse_args()
    image_dir = args.image_dir.resolve() if args.image_dir else newest_session()
    output_file = args.output.resolve()

    print(f"Python: {sys.version.split()[0]} | {sys.executable}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"内部角点：{CHESSBOARD_SIZE}，方格边长：{SQUARE_SIZE} {SQUARE_UNIT}")
    if image_dir is None or not image_dir.is_dir():
        print("错误：未找到照片目录。请先运行采集脚本，或传入照片目录。")
        return 1
    # 只读取采集脚本命名的 PNG，按文件名顺序处理。
    image_files = sorted(image_dir.glob("calibration_*.png"))
    print(f"照片目录：{image_dir} | 找到 {len(image_files)} 张 PNG")
    if len(image_files) < MIN_IMAGES:
        print(f"错误：至少需要 {MIN_IMAGES} 张照片；请继续采集。")
        return 1

    # ===== 3. 建立棋盘格的真实三维坐标 =====
    # 棋盘格位于 Z=0 平面，相邻角点相距 19.2 mm。
    object_template = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    object_template[:, :2] = np.mgrid[
        0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]
    ].T.reshape(-1, 2) * SQUARE_SIZE
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    object_points = []
    image_points = []
    saved_images = []
    image_size = None

    # ===== 4. 逐张读取原图并重新检测角点 =====
    # 不依赖采集时的识别结果；无法读取或角点不完整的照片会跳过。
    for image_path in image_files:
        try:
            encoded = np.fromfile(image_path, dtype=np.uint8)  # 支持中文目录名。
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except (OSError, cv2.error) as exc:
            print(f"跳过无法读取的照片 {image_path.name}：{exc}")
            continue
        if frame is None or frame.size == 0:
            print(f"跳过无法解码的照片：{image_path.name}")
            continue

        # 同一轮标定不得混用不同分辨率的照片。
        current_size = (frame.shape[1], frame.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            print(f"错误：{image_path.name} 分辨率 {current_size} 与其他照片 {image_size} 不同。")
            print("本次标定只能使用同一分辨率的照片。")
            return 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        try:
            found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, flags=flags)
            if not found or corners is None or len(corners) != len(object_template):
                print(f"跳过未检测到完整棋盘格的照片：{image_path.name}")
                continue
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        except cv2.error as exc:
            print(f"跳过角点检测失败的照片 {image_path.name}：{exc}")
            continue
        # 每张有效照片分别对应一组真实坐标和图像中的角点坐标。
        object_points.append(object_template.copy())
        image_points.append(refined.copy())
        saved_images.append(display_path(image_path))

    # ===== 5. 重新确认至少有 15 张有效照片 =====
    print(f"可用于标定的照片：{len(image_points)} 张")
    if len(image_points) < MIN_IMAGES:
        print(f"错误：重新检测后不足 {MIN_IMAGES} 张有效照片；未保存标定参数。")
        return 1

    # ===== 6. 计算内参矩阵、畸变系数以及每张图的外参 =====
    # camera_matrix、dist_coeffs 供后续 Marker 位姿程序使用；外参仅对应各张棋盘格照片。
    try:
        rms_error, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            object_points, image_points, image_size, None, None
        )
        if not (np.isfinite(rms_error) and np.isfinite(camera_matrix).all()
                and np.isfinite(dist_coeffs).all()):
            print("错误：标定结果包含非有限数值，未保存参数。")
            return 1

        # ===== 7. 将三维角点重新投影，计算每张照片的平均像素误差 =====
        per_view_errors = []
        for i, (points_3d, points_2d) in enumerate(zip(object_points, image_points)):
            projected, _ = cv2.projectPoints(
                points_3d, rvecs[i], tvecs[i], camera_matrix, dist_coeffs
            )
            distances = np.linalg.norm(
                points_2d.reshape(-1, 2) - projected.reshape(-1, 2), axis=1
            )
            per_view_errors.append(float(distances.mean()))
        if not np.isfinite(per_view_errors).all():
            print("错误：重投影误差包含非有限数值，未保存参数。")
            return 1
        mean_reprojection_error = float(np.mean(per_view_errors))
    except cv2.error as exc:
        print(f"标定或重投影计算失败，未保存参数：{exc}")
        return 1

    # ===== 8. 在终端展示总体误差、逐张误差和最终参数 =====
    print(f"Image size: {image_size[0]} x {image_size[1]} | Valid images: {len(image_points)}")
    print(f"RMS calibration error: {rms_error:.6f} px")
    print(f"Mean reprojection error: {mean_reprojection_error:.6f} px")
    for i, error in enumerate(per_view_errors):
        print(f"Image #{i + 1}: mean reprojection error={error:.6f} px | {saved_images[i]}")
    print("camera_matrix:\n", camera_matrix)
    print("dist_coeffs:\n", dist_coeffs)
    print("误差应结合画面覆盖范围、清晰度和视角多样性共同判断。")

    # ===== 9. 先写临时 npz 并重新读取核验，再更新正式标定文件 =====
    # 保存原脚本的字段格式，使 vehicle_direction4.py 能继续读取。
    # 若计算、保存或校验失败，已有的正式标定文件不会被替换。
    temp_path = None
    try:
        fd, temp_name = tempfile.mkstemp(prefix=".camera_calibration_", suffix=".npz",
                                         dir=output_file.parent)
        os.close(fd)
        temp_path = Path(temp_name)
        np.savez_compressed(
            temp_path,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            camera_model="pinhole",
            camera_id=CAMERA_ID,
            image_width=image_size[0],
            image_height=image_size[1],
            chessboard_size=np.asarray(CHESSBOARD_SIZE, dtype=np.int32),
            square_size=SQUARE_SIZE,
            square_unit=SQUARE_UNIT,
            opencv_version=cv2.__version__,
            rms_error=rms_error,
            mean_reprojection_error=mean_reprojection_error,
            per_view_reprojection_errors=np.asarray(per_view_errors),
            image_count=len(image_points),
            image_files=np.asarray(saved_images),
            calibration_time=datetime.now().astimezone().isoformat(),
        )
        with np.load(temp_path, allow_pickle=False) as data:
            if not (np.array_equal(data["camera_matrix"], camera_matrix)
                    and np.array_equal(data["dist_coeffs"], dist_coeffs)):
                print("错误：重新读取的参数与计算结果不一致，未更新标定文件。")
                return 1
        temp_path.replace(output_file)
    except (OSError, ValueError) as exc:
        print(f"标定结果保存或读取核验失败：{exc}")
        return 1
    finally:
        # 仅清理本次创建的临时文件。
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    # ===== 10. 报告保存结果，并提醒后续程序核对摄像头与分辨率 =====
    print(f"Saved calibration: {output_file}")
    print("Reload verification: PASSED（camera_matrix、dist_coeffs 已重新读取并核对）")
    print("下游使用时，摄像头和实际分辨率必须与本次标定一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
