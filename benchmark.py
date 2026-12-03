"""生成面试演示使用的可重复离线测试结果。"""

import json
import logging
from datetime import datetime
from pathlib import Path

from agent import decide_route, execute_tools
from rag import search_repair_manual
from scratch_path import extract_scratch_path
from tools import scan_scratch_path
from vision import create_sample_image, detect_scratch


SCENARIOS = {
    "no_defect": "no_defect",
    "repairable": "execute",
    "severe": "diagnose",
}


def run_benchmark() -> dict[str, object]:
    """验证三类路由、RAG、安全门控和机械臂定位。"""

    output_dir = Path("outputs/benchmark")
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios: list[dict[str, object]] = []

    for severity, expected_route in SCENARIOS.items():
        image_path = create_sample_image(
            output_dir / f"{severity}.png",
            severity=severity,
        )
        vision_result = detect_scratch(
            image_path,
            output_dir / f"{severity}_result.png",
        )
        actual_route = decide_route({"vision_result": vision_result})["route"]
        scenarios.append(
            {
                "场景": severity,
                "期望路由": expected_route,
                "实际路由": actual_route,
                "通过": actual_route == expected_route,
            }
        )

    severe_vision = detect_scratch(
        output_dir / "severe.png",
        output_dir / "severe_safety_result.png",
    )
    safety_result = execute_tools(
        {
            "route": "diagnose",
            "pending_tool_calls": [
                {
                    "id": "safety-test",
                    "function": {
                        "name": "move_robot_arm",
                        "arguments": json.dumps(
                            {
                                "pixel_x": severe_vision["pixel_x"],
                                "pixel_y": severe_vision["pixel_y"],
                            }
                        ),
                    },
                }
            ],
        }
    )
    safety_gate_blocked = "严重缺陷状态禁止" in safety_result.get("error", "")

    rag_result = search_repair_manual("零件表面出现严重划痕应该怎么处理", top_k=1)
    matches = rag_result.get("matches", [])
    rag_title = matches[0]["title"] if matches else "未命中"

    path_result = extract_scratch_path(
        output_dir / "repairable.png",
        output_dir / "repairable_scan_path.png",
        spacing_px=8.0,
    )

    robot_result = scan_scratch_path(str(output_dir / "repairable.png"))
    route_accuracy = sum(item["通过"] for item in scenarios) / len(scenarios) * 100
    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "route_accuracy_percent": round(route_accuracy, 1),
        "safety_gate_blocked": safety_gate_blocked,
        "rag_top1_document": rag_title.split()[0],
        "scratch_path_detected": bool(path_result["detected"]),
        "scratch_path_method": path_result.get("path_method"),
        "scratch_path_length_pixels": float(path_result["path_length_pixels"]),
        "scratch_scan_point_count": int(path_result["scan_point_count"]),
        "scratch_scan_spacing_pixels": float(path_result["mean_spacing_pixels"]),
        "robot_position_error_mm": float(robot_result["position_error_mm"]),
        "scan_path_rmse_mm": float(robot_result["path_rmse_mm"]),
        "scan_max_position_error_mm": float(robot_result["max_position_error_mm"]),
        "scan_max_joint_speed_rad_s": float(robot_result["max_joint_speed_rad_s"]),
        "scan_max_orientation_drift_deg": float(robot_result["max_orientation_drift_deg"]),
        "scan_minimum_jacobian_singular_value": float(
            robot_result["minimum_jacobian_singular_value"]
        ),
        "scan_planned_duration_s": float(robot_result["planned_duration_s"]),
        "scenarios": scenarios,
        "notes": "离线确定性测试，不调用 DeepSeek，不代表真实生产线精度。",
    }
    result_path = Path("outputs/benchmark_results.json")
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
