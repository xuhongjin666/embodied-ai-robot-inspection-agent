"""划痕路径提取与坐标转换的确定性检查。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scratch_path import extract_scratch_path
from vision import create_sample_image


def _endpoint_error(
    actual_start: list[int],
    actual_end: list[int],
    expected_start: tuple[int, int],
    expected_end: tuple[int, int],
) -> float:
    actual = np.asarray([actual_start, actual_end], dtype=float)
    expected = np.asarray([expected_start, expected_end], dtype=float)
    direct = np.linalg.norm(actual - expected, axis=1).sum()
    reversed_order = np.linalg.norm(actual - expected[::-1], axis=1).sum()
    return float(min(direct, reversed_order) / 2.0)


def run_checks() -> dict[str, object]:
    output_dir = Path("outputs/path_tests")
    output_dir.mkdir(parents=True, exist_ok=True)

    repairable_image = create_sample_image(
        output_dir / "repairable.png",
        severity="repairable",
    )
    repairable = extract_scratch_path(
        repairable_image,
        output_dir / "repairable_path.png",
        spacing_px=8.0,
    )
    assert repairable["detected"] is True
    assert int(repairable["scan_point_count"]) >= 6
    assert 55.0 <= float(repairable["path_length_pixels"]) <= 70.0
    assert 6.0 <= float(repairable["mean_spacing_pixels"]) <= 8.5
    endpoint_error = _endpoint_error(
        repairable["start_pixel"],
        repairable["end_pixel"],
        (300, 220),
        (350, 250),
    )
    assert endpoint_error <= 4.0

    surface = np.asarray(repairable["surface_path_base_m"], dtype=float)
    inspection = np.asarray(repairable["inspection_path_base_m"], dtype=float)
    assert surface.shape == inspection.shape
    standoff = inspection - surface
    assert np.allclose(standoff[:, 0], -0.05, atol=1e-6)
    assert np.allclose(standoff[:, 1:], 0.0, atol=1e-6)

    severe_image = create_sample_image(
        output_dir / "severe.png",
        severity="severe",
    )
    severe = extract_scratch_path(
        severe_image,
        output_dir / "severe_path.png",
        spacing_px=8.0,
    )
    assert severe["detected"] is True
    assert float(severe["path_length_pixels"]) >= 220.0
    assert int(severe["scan_point_count"]) >= 25

    clean_image = create_sample_image(
        output_dir / "no_defect.png",
        severity="no_defect",
    )
    clean = extract_scratch_path(
        clean_image,
        output_dir / "no_defect_path.png",
    )
    assert clean["detected"] is False

    return {
        "repairable_path_method": repairable["path_method"],
        "repairable_path_length_pixels": repairable["path_length_pixels"],
        "repairable_scan_point_count": repairable["scan_point_count"],
        "repairable_mean_spacing_pixels": repairable["mean_spacing_pixels"],
        "repairable_endpoint_error_pixels": round(endpoint_error, 3),
        "severe_path_length_pixels": severe["path_length_pixels"],
        "severe_scan_point_count": severe["scan_point_count"],
        "no_defect_rejected": not clean["detected"],
    }


if __name__ == "__main__":
    print(json.dumps(run_checks(), ensure_ascii=False, indent=2))
