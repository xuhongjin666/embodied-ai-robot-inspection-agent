"""不调用DeepSeek的端到端回归测试：图像、路径、标定、UR5e执行。"""

import json
import logging

from tools import scan_scratch_path
from vision import create_sample_image


logger = logging.getLogger(__name__)


def run_pipeline() -> dict[str, object]:
    """在一般划痕演示图上执行连续复检，并返回关键指标。"""

    try:
        image_path = create_sample_image(
            "outputs/pipeline/repairable.png",
            severity="repairable",
        )
        result = scan_scratch_path(str(image_path), sensor_standoff_mm=50.0)
        summary = {
            "ok": bool(result.get("ok")),
            "path_method": result.get("path_method"),
            "path_length_pixels": result.get("path_length_pixels"),
            "position_error_mm": result.get("position_error_mm"),
            "path_rmse_mm": result.get("path_rmse_mm"),
            "max_position_error_mm": result.get("max_position_error_mm"),
            "max_joint_speed_rad_s": result.get("max_joint_speed_rad_s"),
            "minimum_jacobian_singular_value": result.get(
                "minimum_jacobian_singular_value"
            ),
            "simulation_gif": result.get("simulation_animation"),
            "error": result.get("error"),
        }
        if not summary["ok"]:
            raise RuntimeError(str(summary["error"] or "连续复检测试失败"))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary
    except Exception:
        logger.exception("端到端回归测试失败")
        raise


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_pipeline()
