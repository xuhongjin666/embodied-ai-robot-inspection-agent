"""UR5e划痕路径热启动执行的离线测试。"""

from __future__ import annotations

import json
from pathlib import Path

from mujoco_robot import execute_scan_path
from scratch_path import extract_scratch_path
from vision import create_sample_image


def run_test() -> dict[str, object]:
    output_dir = Path("outputs/continuous_scan_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = create_sample_image(
        output_dir / "repairable.png",
        severity="repairable",
    )
    path_result = extract_scratch_path(
        image_path,
        output_dir / "scan_path.png",
        spacing_px=8.0,
        sensor_standoff_mm=50.0,
    )
    execution = execute_scan_path(
        inspection_path=path_result["inspection_path_base_m"],
        surface_path=path_result["surface_path_base_m"],
        output_path=output_dir / "ur5e_scan.gif",
        scan_speed_m_s=0.03,
        max_joint_speed_rad_s=1.2,
    )

    assert execution["ok"] is True
    assert execution["executed"] is True
    assert execution["scan_point_count"] == path_result["scan_point_count"]
    assert execution["completed_point_count"] == execution["scan_point_count"]
    assert execution["failed_point_indices"] == []
    assert float(execution["path_rmse_mm"]) <= 0.2
    assert float(execution["max_position_error_mm"]) <= 0.2
    assert float(execution["max_joint_speed_rad_s"]) <= 1.2 + 1e-9
    assert Path(execution["simulation_animation"]).is_file()

    return {
        "scan_point_count": execution["scan_point_count"],
        "path_rmse_mm": round(float(execution["path_rmse_mm"]), 4),
        "max_position_error_mm": round(
            float(execution["max_position_error_mm"]),
            4,
        ),
        "mean_ik_iterations": round(float(execution["mean_ik_iterations"]), 2),
        "max_ik_iterations": execution["max_ik_iterations"],
        "max_joint_speed_rad_s": round(
            float(execution["max_joint_speed_rad_s"]),
            4,
        ),
        "minimum_jacobian_singular_value": round(
            float(execution["minimum_jacobian_singular_value"]),
            6,
        ),
        "max_orientation_drift_deg": round(
            float(execution["max_orientation_drift_deg"]),
            3,
        ),
        "planned_duration_s": round(float(execution["planned_duration_s"]), 3),
        "animation": execution["simulation_animation"],
    }


if __name__ == "__main__":
    print(json.dumps(run_test(), ensure_ascii=False, indent=2))
