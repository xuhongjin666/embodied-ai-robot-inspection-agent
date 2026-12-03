"""提取并重采样划痕中心线，生成机器人复检路径。"""

from __future__ import annotations

import heapq
import json
import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from calibration import apply_sensor_standoff, pixel_to_base_coordinate


logger = logging.getLogger(__name__)
DEFAULT_ROI = (110, 90, 530, 390)


def _scratch_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        _, (width, height), _ = cv2.minAreaRect(contour)
        short_side = min(width, height)
        long_side = max(width, height)
        if short_side <= 0:
            continue
        if area >= 50 and long_side / short_side >= 4.0:
            candidates.append((long_side, contour))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _skeletonize(binary: np.ndarray) -> np.ndarray:
    work = binary.copy()
    skeleton = np.zeros_like(work)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    max_iterations = max(binary.shape)

    for _ in range(max_iterations):
        opened = cv2.morphologyEx(work, cv2.MORPH_OPEN, element)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(work, opened))
        work = cv2.erode(work, element)
        if cv2.countNonZero(work) == 0:
            break
    else:
        raise RuntimeError("中心线细化未在限定次数内结束")

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (skeleton > 0).astype(np.uint8),
        connectivity=8,
    )
    if component_count <= 1:
        raise RuntimeError("没有得到有效的划痕中心线")
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def _pixel_graph(skeleton: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    points = {
        (int(x), int(y))
        for y, x in np.argwhere(skeleton > 0)
    }
    graph: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in points:
        neighbours = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                candidate = (x + dx, y + dy)
                if candidate in points:
                    neighbours.append(candidate)
        graph[(x, y)] = neighbours
    return graph


def _dijkstra(
    graph: dict[tuple[int, int], list[tuple[int, int]]],
    start: tuple[int, int],
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], tuple[int, int]]]:
    distances = {start: 0.0}
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    queue: list[tuple[float, tuple[int, int]]] = [(0.0, start)]

    while queue:
        current_distance, current = heapq.heappop(queue)
        if current_distance > distances[current]:
            continue
        for neighbour in graph[current]:
            edge_length = float(np.hypot(
                neighbour[0] - current[0],
                neighbour[1] - current[1],
            ))
            new_distance = current_distance + edge_length
            if new_distance < distances.get(neighbour, float("inf")):
                distances[neighbour] = new_distance
                previous[neighbour] = current
                heapq.heappush(queue, (new_distance, neighbour))
    return distances, previous


def _longest_centerline(skeleton: np.ndarray) -> np.ndarray:
    graph = _pixel_graph(skeleton)
    if len(graph) < 2:
        raise RuntimeError("划痕中心线像素数量不足")

    endpoints = [point for point, neighbours in graph.items() if len(neighbours) == 1]
    seed = endpoints[0] if endpoints else next(iter(graph))
    first_distances, _ = _dijkstra(graph, seed)
    first = max(first_distances, key=first_distances.get)
    second_distances, previous = _dijkstra(graph, first)
    second = max(second_distances, key=second_distances.get)

    path = [second]
    while path[-1] != first:
        parent = previous.get(path[-1])
        if parent is None:
            raise RuntimeError("中心线路径不连续")
        path.append(parent)
    path.reverse()

    points = np.asarray(path, dtype=float)
    if tuple(points[0]) > tuple(points[-1]):
        points = points[::-1]
    return points


def _principal_axis_centerline(binary: np.ndarray) -> np.ndarray:
    """根据各截面的质心估计连续中心线。"""

    rows, columns = np.where(binary > 0)
    pixels = np.column_stack((columns, rows)).astype(float)
    if len(pixels) < 2:
        raise RuntimeError("划痕区域像素数量不足")

    center = pixels.mean(axis=0)
    centered = pixels - center
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    if axis[0] < 0 or (abs(axis[0]) < 1e-9 and axis[1] < 0):
        axis = -axis
    normal = np.array([-axis[1], axis[0]], dtype=float)

    longitudinal = centered @ axis
    lateral = centered @ normal
    start = float(longitudinal.min())
    bin_ids = np.floor(longitudinal - start).astype(int)
    centerline = []
    for bin_id in np.unique(bin_ids):
        selected = bin_ids == bin_id
        longitudinal_center = float(np.median(longitudinal[selected]))
        lateral_center = float(np.median(lateral[selected]))
        centerline.append(center + axis * longitudinal_center + normal * lateral_center)

    points = np.asarray(centerline, dtype=float)
    if len(points) < 2:
        raise RuntimeError("PCA中心线拟合失败")
    return points


def _smooth_polyline(points: np.ndarray, window: int = 5) -> np.ndarray:
    if len(points) < window:
        return points.copy()
    padding = window // 2
    padded = np.pad(points, ((padding, padding), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    smoothed = np.column_stack(
        [np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(2)]
    )
    smoothed[0] = points[0]
    smoothed[-1] = points[-1]
    return smoothed


def _resample_polyline(points: np.ndarray, spacing_px: float) -> np.ndarray:
    if spacing_px <= 0:
        raise ValueError("扫描点间距必须大于0")
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segment_lengths)]
    total_length = float(cumulative[-1])
    if total_length <= 0:
        raise RuntimeError("中心线长度为0")

    distances = np.arange(0.0, total_length, spacing_px)
    if len(distances) == 0 or total_length - distances[-1] > 1e-6:
        distances = np.r_[distances, total_length]
    return np.column_stack(
        [np.interp(distances, cumulative, points[:, axis]) for axis in range(2)]
    )


def _base_path(
    pixels: np.ndarray,
    sensor_standoff_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not 20.0 <= sensor_standoff_mm <= 100.0:
        raise ValueError("传感器复检距离必须在20到100 mm之间")
    surface = np.asarray(
        [
            pixel_to_base_coordinate(int(round(x)), int(round(y)))
            for x, y in pixels
        ],
        dtype=float,
    )
    inspection = np.asarray(
        [apply_sensor_standoff(point, sensor_standoff_mm) for point in surface],
        dtype=float,
    )
    return surface, inspection


def _draw_path(
    image: np.ndarray,
    contour: np.ndarray,
    centerline: np.ndarray,
    scan_points: np.ndarray,
) -> np.ndarray:
    annotated = image.copy()
    cv2.drawContours(annotated, [contour], -1, (0, 0, 255), 2)
    cv2.polylines(
        annotated,
        [np.rint(centerline).astype(np.int32)],
        False,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    for point in np.rint(scan_points).astype(int):
        cv2.circle(annotated, tuple(point), 4, (0, 255, 255), -1)
    start = tuple(np.rint(scan_points[0]).astype(int))
    end = tuple(np.rint(scan_points[-1]).astype(int))
    cv2.circle(annotated, start, 7, (255, 80, 0), -1)
    cv2.circle(annotated, end, 7, (0, 0, 255), -1)
    cv2.putText(annotated, "START", (start[0] + 8, start[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated, "END", (end[0] + 8, end[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    return annotated


def extract_scratch_path(
    image_path: str | Path,
    output_path: str | Path = "outputs/scratch_scan_path.png",
    spacing_px: float = 8.0,
    sensor_standoff_mm: float = 50.0,
    roi: Sequence[int] = DEFAULT_ROI,
) -> dict[str, object]:
    """返回沿划痕排序并等间距采样的扫描路径。"""

    try:
        source = Path(image_path)
        output = Path(output_path)
        if not source.is_file():
            raise FileNotFoundError(f"找不到图片：{source}")
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"OpenCV无法读取图片：{source}")
        if len(roi) != 4:
            raise ValueError("roi必须包含x1、y1、x2、y2")
        x1, y1, x2, y2 = (int(value) for value in roi)
        height, width = image.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("roi超出图像范围")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = cv2.inRange(gray[y1:y2, x1:x2], 0, 80)
        contour = _scratch_contour(mask)
        output.parent.mkdir(parents=True, exist_ok=True)
        if contour is None:
            if not cv2.imwrite(str(output), image):
                raise OSError(f"路径结果保存失败：{output}")
            return {
                "detected": False,
                "source_image": str(source),
                "path_image": str(output),
                "reason": "没有找到满足细长比条件的划痕",
            }

        contour_mask = np.zeros_like(mask)
        cv2.drawContours(contour_mask, [contour], -1, 255, thickness=-1)
        skeleton = _skeletonize(contour_mask)
        skeleton_centerline = _longest_centerline(skeleton)
        skeleton_length = float(
            np.linalg.norm(np.diff(skeleton_centerline, axis=0), axis=1).sum()
        )
        rectangle_long_side = float(max(cv2.minAreaRect(contour)[1]))
        path_method = "morphological_skeleton"
        if skeleton_length < rectangle_long_side * 0.6:
            logger.info(
                "骨架中心线不连续，切换PCA截面质心：%.2f/%.2f px",
                skeleton_length,
                rectangle_long_side,
            )
            centerline_raw = _principal_axis_centerline(contour_mask)
            path_method = "pca_cross_section_centroid"
        else:
            centerline_raw = skeleton_centerline
        centerline = _smooth_polyline(centerline_raw)
        scan_points = _resample_polyline(centerline, spacing_px)

        offset = np.array([x1, y1], dtype=float)
        centerline_global = centerline + offset
        scan_points_global = scan_points + offset
        contour_global = contour.copy()
        contour_global[:, :, 0] += x1
        contour_global[:, :, 1] += y1
        surface_path, inspection_path = _base_path(
            scan_points_global,
            sensor_standoff_mm,
        )

        annotated = _draw_path(
            image,
            contour_global,
            centerline_global,
            scan_points_global,
        )
        if not cv2.imwrite(str(output), annotated):
            raise OSError(f"路径结果保存失败：{output}")

        segment_lengths = np.linalg.norm(np.diff(scan_points_global, axis=0), axis=1)
        result = {
            "detected": True,
            "start_pixel": np.rint(scan_points_global[0]).astype(int).tolist(),
            "end_pixel": np.rint(scan_points_global[-1]).astype(int).tolist(),
            "center_pixel": np.rint(scan_points_global[len(scan_points_global) // 2]).astype(int).tolist(),
            "path_pixels": np.round(scan_points_global, 2).tolist(),
            "surface_path_base_m": np.round(surface_path, 6).tolist(),
            "inspection_path_base_m": np.round(inspection_path, 6).tolist(),
            "path_length_pixels": round(float(segment_lengths.sum()), 2),
            "scan_point_count": int(len(scan_points_global)),
            "mean_spacing_pixels": round(float(segment_lengths.mean()), 2),
            "requested_spacing_pixels": float(spacing_px),
            "sensor_standoff_mm": float(sensor_standoff_mm),
            "coordinate_source": "simulated_planar_calibration",
            "path_method": path_method,
            "source_image": str(source),
            "path_image": str(output),
        }
        logger.info(
            "划痕扫描路径生成：points=%d, length=%.2f px, spacing=%.2f px",
            result["scan_point_count"],
            result["path_length_pixels"],
            result["mean_spacing_pixels"],
        )
        return result
    except (FileNotFoundError, TypeError, ValueError) as exc:
        logger.warning("划痕路径参数错误：%s", exc)
        raise
    except cv2.error as exc:
        logger.exception("OpenCV划痕路径处理失败")
        raise RuntimeError(f"OpenCV划痕路径处理失败：{exc}") from exc
    except Exception as exc:
        logger.exception("划痕扫描路径生成失败")
        raise RuntimeError(f"划痕扫描路径生成失败：{exc}") from exc


def main() -> None:
    from vision import create_sample_image

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    image_path = create_sample_image(
        "data/path_demo_repairable.png",
        severity="repairable",
    )
    result = extract_scratch_path(image_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
