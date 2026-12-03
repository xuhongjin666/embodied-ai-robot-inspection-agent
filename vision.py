import logging
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


logger = logging.getLogger(__name__)


def create_sample_image(
    output_path: str | Path = "data/sample_part.png",
    severity: Literal["severe", "repairable", "no_defect"] = "severe",
) -> Path:
    """生成用于演示指定严重程度的模拟零件图片。"""

    try:
        if severity not in {"severe", "repairable", "no_defect"}:
            raise ValueError(f"不支持的演示缺陷等级：{severity}")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 深色背景，图像尺寸为 640×480
        image = np.full((480, 640, 3), 35, dtype=np.uint8)

        # 模拟一块矩形金属板
        cv2.rectangle(
            image,
            (100, 80),
            (540, 400),
            (185, 185, 185),
            thickness=-1,
        )
        cv2.rectangle(
            image,
            (100, 80),
            (540, 400),
            (230, 230, 230),
            thickness=3,
        )

        # 四个安装孔
        hole_centers = [
            (150, 130),
            (490, 130),
            (150, 350),
            (490, 350),
        ]

        for center in hole_centers:
            cv2.circle(
                image,
                center,
                18,
                (45, 45, 45),
                thickness=-1,
            )

        # 严重划痕超过 150 像素；轻微划痕用于触发机械臂仿真分支。
        if severity != "no_defect":
            scratch_start, scratch_end = (
                ((235, 175), (420, 300))
                if severity == "severe"
                else ((300, 220), (350, 250))
            )
            cv2.line(
                image,
                scratch_start,
                scratch_end,
                (25, 25, 25),
                thickness=5,
            )

        if not cv2.imwrite(str(output_path), image):
            raise OSError(f"图片保存失败：{output_path}")

        logger.info("%s 演示图片已生成：%s", severity, output_path)
        return output_path

    except Exception as exc:
        logger.exception("生成模拟图片失败")
        raise RuntimeError(f"生成模拟图片失败：{exc}") from exc


def detect_scratch(
    image_path: str | Path,
    result_path: str | Path = "outputs/detection_result.png",
) -> dict[str, object]:
    """检测细长的深色划痕，并返回其中心像素坐标。"""

    try:
        image_path = Path(image_path)
        result_path = Path(result_path)

        if not image_path.exists():
            raise FileNotFoundError(f"找不到图片：{image_path}")

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"OpenCV 无法读取图片：{image_path}")

        height, width = image.shape[:2]
        logger.info("读取图片成功，尺寸：%s×%s", width, height)

        # 当前 ROI 对应模拟金属板的内部区域
        x1, y1, x2, y2 = 110, 90, 530, 390

        if width < x2 or height < y2:
            raise ValueError("图片尺寸过小，无法使用当前检测区域")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        roi = gray[y1:y2, x1:x2]

        # 提取灰度值低于 80 的深色区域
        mask = cv2.inRange(roi, 0, 80)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates: list[tuple[float, np.ndarray]] = []

        for contour in contours:
            area = cv2.contourArea(contour)
            rectangle = cv2.minAreaRect(contour)
            rect_width, rect_height = rectangle[1]

            short_side = min(rect_width, rect_height)
            long_side = max(rect_width, rect_height)

            if short_side <= 0:
                continue

            aspect_ratio = long_side / short_side

            # 安装孔接近圆形，划痕通常又细又长
            if area >= 50 and aspect_ratio >= 4:
                candidates.append((long_side, contour))

        if not candidates:
            logger.warning("没有发现符合条件的划痕")
            result_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(result_path), image):
                raise OSError(f"检测结果保存失败：{result_path}")
            return {
                "detected": False,
                "defect_type": None,
                "pixel_x": None,
                "pixel_y": None,
                "severity": None,
                "length_pixels": 0,
                "source_image": str(image_path),
                "result_image": str(result_path),
            }

        length_pixels, scratch_contour = max(
            candidates,
            key=lambda item: item[0],
        )

        rectangle = cv2.minAreaRect(scratch_contour)
        center_x, center_y = rectangle[0]

        # ROI 内坐标转换为整张图片的像素坐标
        pixel_x = int(round(center_x + x1))
        pixel_y = int(round(center_y + y1))

        severity = (
            "severe"
            if length_pixels >= 150
            else "repairable"
        )

        # 将轮廓坐标从 ROI 转换到原图
        shifted_contour = scratch_contour.copy()
        shifted_contour[:, :, 0] += x1
        shifted_contour[:, :, 1] += y1

        annotated = image.copy()

        cv2.drawContours(
            annotated,
            [shifted_contour],
            -1,
            (0, 0, 255),
            thickness=2,
        )

        cv2.circle(
            annotated,
            (pixel_x, pixel_y),
            7,
            (0, 255, 255),
            thickness=-1,
        )

        cv2.putText(
            annotated,
            f"scratch ({pixel_x}, {pixel_y})",
            (pixel_x + 10, pixel_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            thickness=2,
        )

        result_path.parent.mkdir(parents=True, exist_ok=True)

        if not cv2.imwrite(str(result_path), annotated):
            raise OSError(f"检测结果保存失败：{result_path}")

        result = {
            "detected": True,
            "defect_type": "scratch",
            "pixel_x": pixel_x,
            "pixel_y": pixel_y,
            "severity": severity,
            "length_pixels": round(float(length_pixels), 2),
            "source_image": str(image_path),
            "result_image": str(result_path),
        }

        logger.info("划痕检测结果：%s", result)
        return result

    except (FileNotFoundError, ValueError) as exc:
        logger.error("图片检测失败：%s", exc)
        raise

    except cv2.error as exc:
        logger.exception("OpenCV 执行失败")
        raise RuntimeError(f"OpenCV 执行失败：{exc}") from exc

    except Exception as exc:
        logger.exception("检测划痕时发生未知异常")
        raise RuntimeError(f"检测划痕失败：{exc}") from exc


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    try:
        sample_path = create_sample_image()
        result = detect_scratch(sample_path)

        print("\n检测结果：")
        for key, value in result.items():
            print(f"{key}: {value}")

    except Exception as exc:
        logger.exception("视觉模块运行失败")
        print(f"视觉模块运行失败：{exc}")


if __name__ == "__main__":
    main()
