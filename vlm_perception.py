"""使用DeepSeek多模态模型生成视觉动作候选。"""

import base64
import json
import logging
import mimetypes
import os
from pathlib import Path
from typing import Literal

from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field, ValidationError, model_validator

from config import get_settings
from calibration import pixel_to_base_coordinate


logger = logging.getLogger(__name__)

VLM_SYSTEM_PROMPT = """你是工业机器人二维主动视觉系统中的VLM感知模块。

你的职责：
1. 判断图片中是否存在零件表面划痕。
2. 判断划痕属于一般疑似划痕还是明显严重划痕。
3. 给出划痕中心在图片中的归一化二维坐标。
4. 生成动作候选，但不能声称机械臂已经执行。

动作规则：
- 未发现划痕：action_type = "pass"
- 划痕长度小于零件板宽度约35%，且未穿过安装孔或关键边缘：severity = "suspected"，action_type = "move_camera_for_reinspection"
- 划痕长度达到零件板宽度约35%，或穿过安装孔、关键边缘：severity = "severe"，action_type = "stop_and_diagnose"
- 图片无法判断或置信度过低：action_type = "hold"

判定一般划痕和严重划痕时，必须比较划痕长度与灰色零件板宽度，不能因为图片中存在明显划痕就自动判为severe。

坐标规则：
- target_u_norm和target_v_norm必须在0到1之间。
- 图片左上角是(0, 0)，右下角是(1, 1)。
- 坐标取划痕中心位置。
- 没有目标时坐标必须为null。
- 不允许从单张RGB图片编造真实三维坐标。
- 三维坐标由后端标定模块计算。

只返回一个合法JSON对象，不要输出Markdown或额外文字。

JSON示例：
{
  "defect_present": true,
  "defect_type": "scratch",
  "severity": "suspected",
  "action_type": "move_camera_for_reinspection",
  "target_u_norm": 0.51,
  "target_v_norm": 0.49,
  "confidence": 0.88,
  "reason": "发现细长暗色线状区域，需要近距离复检"
}
"""


class VLMObservation(BaseModel):
    """VLM允许输出的字段。"""

    defect_present: bool
    defect_type: Literal["none", "scratch", "unknown"]
    severity: Literal["none", "suspected", "severe", "unknown"]
    action_type: Literal[
        "pass",
        "move_camera_for_reinspection",
        "stop_and_diagnose",
        "hold",
    ]
    target_u_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    target_v_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def validate_action_and_target(self):
        has_target = (
            self.target_u_norm is not None
            and self.target_v_norm is not None
        )
        if self.action_type == "move_camera_for_reinspection" and not has_target:
            raise ValueError("复检动作必须提供目标坐标")
        if not self.defect_present and has_target:
            raise ValueError("未发现缺陷时不应提供目标坐标")
        if self.action_type == "pass" and self.defect_present:
            raise ValueError("发现缺陷时不能直接执行pass")
        return self


def image_to_data_url(image_path: str | Path) -> str:
    """把本地图片转换为DeepSeek可读取的Base64 URL。"""

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到图片：{path}")

    mime_type, _ = mimetypes.guess_type(path.name)
    allowed_types = {"image/jpeg", "image/png", "image/gif", "image/webp"}
    if mime_type not in allowed_types:
        raise ValueError(f"不支持的图片格式：{mime_type}")

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def call_vlm(image_path: str | Path) -> VLMObservation:
    """调用DeepSeek多模态模型并验证JSON结果。"""

    settings = get_settings(require_api_key=True)
    model = os.getenv("DEEPSEEK_VLM_MODEL", "deepseek-flash").strip()
    client = OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=settings.timeout_seconds,
        max_retries=2,
    )
    data_url = image_to_data_url(image_path)

    for attempt in range(2):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": VLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "分析该工业零件图片，按规定JSON输出感知结果和动作候选。",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url, "detail": "original"},
                        },
                    ],
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=600,
            stream=False,
            extra_body={"thinking": {"type": "disabled"}},
        )
        content = response.choices[0].message.content or ""
        if content.strip():
            try:
                return VLMObservation.model_validate_json(content)
            except ValidationError as exc:
                raise ValueError(f"VLM输出不符合动作Schema：{exc}") from exc
        logger.warning("第%s次VLM响应为空，准备重试", attempt + 1)

    raise RuntimeError("VLM连续两次返回空内容")


def build_action_instruction(
    observation: VLMObservation,
    image_path: str | Path,
) -> dict[str, object]:
    """用标定模块把VLM二维结果转换为三维动作候选。"""

    with Image.open(image_path) as image:
        width, height = image.size

    pixel_target = None
    robot_target = None
    if (
        observation.action_type == "move_camera_for_reinspection"
        and observation.target_u_norm is not None
        and observation.target_v_norm is not None
    ):
        pixel_x = round(observation.target_u_norm * (width - 1))
        pixel_y = round(observation.target_v_norm * (height - 1))
        base_xyz = pixel_to_base_coordinate(pixel_x=pixel_x, pixel_y=pixel_y)
        pixel_target = {"x": pixel_x, "y": pixel_y}
        robot_target = {
            "x": round(float(base_xyz[0]), 6),
            "y": round(float(base_xyz[1]), 6),
            "z": round(float(base_xyz[2]), 6),
            "unit": "m",
        }

    return {
        "schema_version": "1.0",
        "action_type": observation.action_type,
        "target": {"pixel": pixel_target, "robot_base": robot_target},
        "perception": {
            "defect_present": observation.defect_present,
            "defect_type": observation.defect_type,
            "severity": observation.severity,
            "confidence": observation.confidence,
            "reason": observation.reason,
        },
        "coordinate_source": (
            "simulated_camera_calibration" if robot_target is not None else None
        ),
        "safety": {
            "approved": False,
            "requires_langgraph_safety_check": True,
        },
    }


def analyze_image(image_path: str | Path) -> dict[str, object]:
    """完整执行VLM感知和几何坐标转换。"""

    try:
        observation = call_vlm(image_path)
        return build_action_instruction(observation, image_path)
    except (FileNotFoundError, ValueError, RuntimeError):
        logger.exception("VLM感知失败")
        raise
    except Exception as exc:
        logger.exception("VLM发生未知错误")
        raise RuntimeError(f"VLM感知失败：{exc}") from exc


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    result = analyze_image("data/demo_repairable.png")
    print(json.dumps(result, ensure_ascii=False, indent=2))
