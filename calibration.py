"""二维图像坐标与机器人基座坐标之间的模拟标定。

当前项目没有深度相机，因此这里使用“零件位于固定平面”的假设深度。
该模块用于验证坐标链路，不能替代真实相机标定和手眼标定。
"""

import logging
from collections.abc import Sequence

import numpy as np


logger = logging.getLogger(__name__)

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
DEFAULT_PLANE_DEPTH_M = 0.55

# 模拟针孔相机内参：fx、fy、cx、cy。
CAMERA_MATRIX = np.array(
    [
        [600.0, 0.0, 320.0],
        [0.0, 600.0, 240.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=float,
)

# 相机坐标系到机器人基座坐标系的模拟手眼外参。
# camera: X向右、Y向下、Z向前；base: X向前、Y向左、Z向上。
CAMERA_TO_BASE = np.array(
    [
        [0.0, 0.0, 1.0, -0.20],
        [-1.0, 0.0, 0.0, 0.00],
        [0.0, -1.0, 0.0, 0.35],
        [0.0, 0.0, 0.0, 1.00],
    ],
    dtype=float,
)

# 传感器由相机侧接近零件，安全距离沿基座-X方向建立。
SURFACE_NORMAL_BASE = np.array([-1.0, 0.0, 0.0], dtype=float)


def pixel_to_base_coordinate(
    pixel_x: int,
    pixel_y: int,
    depth_m: float = DEFAULT_PLANE_DEPTH_M,
    camera_matrix: np.ndarray = CAMERA_MATRIX,
    camera_to_base: np.ndarray = CAMERA_TO_BASE,
) -> np.ndarray:
    """把像素坐标投影到固定工件平面，再变换到机器人基座系。"""

    try:
        if not isinstance(pixel_x, int) or not isinstance(pixel_y, int):
            raise TypeError("pixel_x和pixel_y必须是整数")
        if not 0 <= pixel_x < IMAGE_WIDTH or not 0 <= pixel_y < IMAGE_HEIGHT:
            raise ValueError(f"像素坐标超出{IMAGE_WIDTH}x{IMAGE_HEIGHT}图像范围")
        if not np.isfinite(depth_m) or depth_m <= 0:
            raise ValueError("固定平面深度必须是正数")

        intrinsic = np.asarray(camera_matrix, dtype=float)
        extrinsic = np.asarray(camera_to_base, dtype=float)
        if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
            raise ValueError("camera_matrix必须是有效的3x3矩阵")
        if extrinsic.shape != (4, 4) or not np.all(np.isfinite(extrinsic)):
            raise ValueError("camera_to_base必须是有效的4x4矩阵")

        fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
        cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
        if fx <= 0 or fy <= 0:
            raise ValueError("相机焦距必须大于0")

        camera_point = np.array(
            [
                (pixel_x - cx) * depth_m / fx,
                (pixel_y - cy) * depth_m / fy,
                depth_m,
                1.0,
            ],
            dtype=float,
        )
        base_point = extrinsic @ camera_point
        if abs(float(base_point[3])) < 1e-12:
            raise ValueError("齐次坐标的尺度为0")
        base_xyz = base_point[:3] / base_point[3]
        logger.info(
            "像素坐标(%d, %d) -> 基座坐标%s m（固定平面假设）",
            pixel_x,
            pixel_y,
            np.round(base_xyz, 5),
        )
        return base_xyz
    except (TypeError, ValueError):
        logger.exception("像素坐标转换参数错误")
        raise
    except Exception as exc:
        logger.exception("像素坐标转换失败")
        raise RuntimeError(f"像素坐标转换失败：{exc}") from exc


def apply_sensor_standoff(
    surface_position: Sequence[float],
    sensor_standoff_mm: float,
    surface_normal: Sequence[float] = SURFACE_NORMAL_BASE,
) -> np.ndarray:
    """沿工件表面法向生成非接触传感器的安全复检位置。"""

    try:
        surface = np.asarray(surface_position, dtype=float)
        normal = np.asarray(surface_normal, dtype=float)
        if surface.shape != (3,) or not np.all(np.isfinite(surface)):
            raise ValueError("surface_position必须包含三个有效坐标")
        if normal.shape != (3,) or not np.all(np.isfinite(normal)):
            raise ValueError("surface_normal必须包含三个有效坐标")
        normal_length = float(np.linalg.norm(normal))
        if normal_length <= 1e-9:
            raise ValueError("surface_normal不能为零向量")
        if not 20.0 <= float(sensor_standoff_mm) <= 100.0:
            raise ValueError("传感器复检距离必须在20到100 mm之间")

        return surface + normal / normal_length * (float(sensor_standoff_mm) / 1000.0)
    except (TypeError, ValueError):
        logger.exception("传感器安全距离参数错误")
        raise
    except Exception as exc:
        logger.exception("传感器复检位置计算失败")
        raise RuntimeError(f"传感器复检位置计算失败：{exc}") from exc
