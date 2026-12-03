import json
import logging
from collections.abc import Callable

from calibration import apply_sensor_standoff, pixel_to_base_coordinate
from mujoco_robot import execute_scan_path, simulate_reinspection
from rag import search_repair_manual
from scratch_path import extract_scratch_path


logger = logging.getLogger(__name__)


def fetch_repair_manual(query: str) -> dict[str, object]:
    """从本地维修手册检索相关内容。"""

    try:
        logger.info("调用本地 RAG：%s", query)

        return search_repair_manual(
            query=query,
            top_k=3,
        )

    except Exception as exc:
        logger.exception("维修手册工具执行失败")

        return {
            "ok": False,
            "query": query,
            "matches": [],
            "error": f"维修手册工具执行失败：{exc}",
        }

# 演示库存与真实工厂系统隔离，避免误发维修任务。
def check_spare_parts(
    part_name: str,
    quantity: int,
) -> dict[str, object]:
    """查询备件库存是否满足需求。"""

    try:
        if not isinstance(part_name, str):
            raise TypeError("part_name 必须是字符串")

        part_name = part_name.strip()
        if not part_name:
            raise ValueError("备件名称不能为空")

        if not isinstance(quantity, int):
            raise TypeError("quantity 必须是整数")

        if quantity <= 0:
            raise ValueError("quantity 必须大于 0")

        inventory = {
            "抛光片": 12,
            "砂纸": 30,
            "清洗剂": 8,
            "末端执行器": 2,
        }

        stock = inventory.get(part_name, 0)
        enough = stock >= quantity

        logger.info(
            "查询备件：名称=%s，需求=%s，库存=%s",
            part_name,
            quantity,
            stock,
        )

        return {
            "ok": True,
            "part_name": part_name,
            "requested_quantity": quantity,
            "stock": stock,
            "enough": enough,
        }

    except (TypeError, ValueError) as exc:
        logger.warning("库存查询参数错误：%s", exc)
        return {
            "ok": False,
            "error": str(exc),
        }

    except Exception as exc:
        logger.exception("库存查询失败")
        return {
            "ok": False,
            "error": f"库存查询失败：{exc}",
        }


def move_robot_arm(
    pixel_x: int,
    pixel_y: int,
    sensor_standoff_mm: float = 50.0,
) -> dict[str, object]:
    """用开源UR5e模型把末端移动到缺陷上方的模拟复检位。"""

    try:
        if not 20.0 <= float(sensor_standoff_mm) <= 100.0:
            raise ValueError("传感器复检距离必须在20到100 mm之间")
        logger.info(
            "收到机械臂移动任务：pixel=(%s, %s)，standoff=%.1f mm",
            pixel_x,
            pixel_y,
            sensor_standoff_mm,
        )

        surface_position = pixel_to_base_coordinate(
            pixel_x=pixel_x,
            pixel_y=pixel_y,
        )
        sensor_standoff_m = float(sensor_standoff_mm) / 1000.0
        inspection_position = apply_sensor_standoff(
            surface_position,
            sensor_standoff_mm,
        )
        simulation = simulate_reinspection(
            inspection_target=inspection_position,
            surface_target=surface_position,
            output_path="outputs/robot_motion_latest.png",
        )

        error_mm = float(simulation.get("position_error_m", float("inf"))) * 1000.0
        if not bool(simulation.get("ok")):
            logger.warning("UR5e复检定位失败：%s", simulation.get("error"))
            return {
                "ok": False,
                "executed": False,
                "mode": "mujoco_ur5e_open_source_simulation",
                "task": "secondary_inspection_positioning",
                "target_pixel": {"x": pixel_x, "y": pixel_y},
                "surface_target_base_m": surface_position.tolist(),
                "inspection_target_base_m": inspection_position.tolist(),
                "sensor_standoff_mm": sensor_standoff_m * 1000.0,
                "position_error_mm": error_mm,
                "error": str(simulation.get("error", "UR5e复检定位失败")),
            }

        return {
            "ok": True,
            "executed": True,
            "hardware_executed": False,
            "mode": "mujoco_ur5e_open_source_simulation",
            "visual_backend": simulation["visual_backend"],
            "parameter_source": simulation["parameter_source"],
            "appearance_source": simulation["appearance_source"],
            "task": "secondary_inspection_positioning",
            "sensor": "simulated_reinspection_camera",
            "sensor_measurement_completed": False,
            "target_pixel": {"x": pixel_x, "y": pixel_y},
            "surface_target_base_m": surface_position.tolist(),
            "inspection_target_base_m": inspection_position.tolist(),
            "sensor_standoff_mm": sensor_standoff_m * 1000.0,
            "joint_angles_deg": simulation["joint_angles_deg"].tolist(),
            "end_position_m": simulation["end_position"].tolist(),
            "position_error_mm": error_mm,
            "iterations": int(simulation["iterations"]),
            "simulation_image": str(simulation["simulation_image"]),
            "message": (
                "开源UR5e已携带模拟复检相机移动至缺陷上方；"
                "当前只验证定位过程，尚未生成真实传感器测量值。"
            ),
        }

    except (TypeError, ValueError) as exc:
        logger.warning("机械臂移动参数错误：%s", exc)
        return {
            "ok": False,
            "executed": False,
            "error": str(exc),
        }

    except Exception as exc:
        logger.exception("机械臂移动任务失败")
        return {
            "ok": False,
            "executed": False,
            "error": f"机械臂移动任务失败：{exc}",
        }


def scan_scratch_path(
    image_path: str,
    sensor_standoff_mm: float = 50.0,
) -> dict[str, object]:
    """提取划痕中心线，并让UR5e沿等间距路径连续复检。"""

    try:
        path_result = extract_scratch_path(
            image_path=image_path,
            output_path="outputs/scratch_scan_path_latest.png",
            spacing_px=8.0,
            sensor_standoff_mm=sensor_standoff_mm,
        )
        if not bool(path_result.get("detected")):
            return {
                "ok": False,
                "executed": False,
                "error": str(path_result.get("reason", "没有生成划痕扫描路径")),
                "path_image": path_result.get("path_image"),
            }

        execution = execute_scan_path(
            inspection_path=path_result["inspection_path_base_m"],
            surface_path=path_result["surface_path_base_m"],
            output_path="outputs/ur5e_scan_latest.gif",
            scan_speed_m_s=0.03,
            max_joint_speed_rad_s=1.2,
        )
        if not bool(execution.get("ok")):
            return {
                **execution,
                "path_image": path_result["path_image"],
                "path_result": path_result,
            }

        return {
            **execution,
            "hardware_executed": False,
            "mode": "mujoco_ur5e_continuous_scan",
            "task": "scratch_centerline_reinspection",
            "sensor": "simulated_reinspection_camera",
            "sensor_measurement_completed": False,
            "sensor_standoff_mm": float(sensor_standoff_mm),
            "path_image": path_result["path_image"],
            "path_method": path_result["path_method"],
            "path_length_pixels": path_result["path_length_pixels"],
            "scan_spacing_pixels": path_result["mean_spacing_pixels"],
            "start_pixel": path_result["start_pixel"],
            "end_pixel": path_result["end_pixel"],
            "center_pixel": path_result["center_pixel"],
            "message": (
                "UR5e已按等弧长扫描点完成划痕中心线复检仿真；"
                "当前只验证轨迹规划和跟踪，不代表真实传感器测量。"
            ),
        }
    except (TypeError, ValueError) as exc:
        logger.warning("连续复检参数错误：%s", exc)
        return {"ok": False, "executed": False, "error": str(exc)}
    except Exception as exc:
        logger.exception("连续划痕复检失败")
        return {
            "ok": False,
            "executed": False,
            "error": f"连续划痕复检失败：{exc}",
        }


# Agent只通过这组Schema调用业务工具。
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_repair_manual",
            "description": (
                "根据工业设备故障或零件缺陷描述，"
                "检索维修手册并返回处理建议。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "需要查询的故障现象，例如："
                            "工件表面存在严重划痕。"
                        ),
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_spare_parts",
            "description": "查询维修所需备件的当前模拟库存。",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_name": {
                        "type": "string",
                        "description": "备件名称，例如抛光片或砂纸。",
                    },
                    "quantity": {
                        "type": "integer",
                        "description": "需要的备件数量。",
                        "minimum": 1,
                    },
                },
                "required": ["part_name", "quantity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_robot_arm",
            "description": (
                "根据视觉检测得到的像素坐标，"
                "驱动机械臂携带激光轮廓传感器移动到缺陷上方的复检位。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pixel_x": {
                        "type": "integer",
                        "description": "缺陷中心的横向像素坐标。",
                        "minimum": 0,
                        "maximum": 639,
                    },
                    "pixel_y": {
                        "type": "integer",
                        "description": "缺陷中心的纵向像素坐标。",
                        "minimum": 0,
                        "maximum": 479,
                    },
                    "sensor_standoff_mm": {
                        "type": "number",
                        "description": "二维复检相机或传感器与工件表面的安全距离，单位mm。",
                        "minimum": 20.0,
                        "maximum": 100.0,
                        "default": 50.0,
                    },
                },
                "required": ["pixel_x", "pixel_y"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scan_scratch_path",
            "description": (
                "从零件图片提取划痕中心线，并驱动开源UR5e沿等间距轨迹连续复检。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "需要复检的本地零件图片路径。",
                    },
                    "sensor_standoff_mm": {
                        "type": "number",
                        "minimum": 20.0,
                        "maximum": 100.0,
                        "default": 50.0,
                    },
                },
                "required": ["image_path"],
                "additionalProperties": False,
            },
        },
    },
]


ToolFunction = Callable[..., dict[str, object]]

TOOL_FUNCTIONS: dict[str, ToolFunction] = {
    "fetch_repair_manual": fetch_repair_manual,
    "check_spare_parts": check_spare_parts,
    "move_robot_arm": move_robot_arm,
    "scan_scratch_path": scan_scratch_path,
}


def call_tool(
    tool_name: str,
    arguments: dict[str, object],
) -> dict[str, object]:
    """根据工具名称执行对应的 Python 函数。"""

    try:
        tool_function = TOOL_FUNCTIONS.get(tool_name)

        if tool_function is None:
            raise ValueError(f"未知工具：{tool_name}")

        logger.info(
            "执行工具：name=%s, arguments=%s",
            tool_name,
            arguments,
        )

        return tool_function(**arguments)

    except (TypeError, ValueError) as exc:
        logger.warning("工具调用失败：%s", exc)
        return {
            "ok": False,
            "error": str(exc),
        }

    except Exception as exc:
        logger.exception("执行工具时发生未知异常")
        return {
            "ok": False,
            "error": f"工具执行失败：{exc}",
        }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    test_results = {
        "manual": fetch_repair_manual("严重划痕处理方法"),
        "inventory": check_spare_parts("抛光片", 2),
        "robot": move_robot_arm(328, 238),
    }

    print("\n工具测试结果：")
    print(
        json.dumps(
            test_results,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n已注册的工具：")
    for schema in TOOL_SCHEMAS:
        print("-", schema["function"]["name"])


if __name__ == "__main__":
    main()
