"""让对话Agent直接查看原图并复核VLM结构化结果。"""

import json
import logging
import os
from pathlib import Path
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field, model_validator

from config import get_settings
from vlm_perception import image_to_data_url


logger = logging.getLogger(__name__)

REVIEW_PROMPT = """你是工业机器人视觉系统中的Agent视觉复核节点。
你会同时收到工业零件原始图片和第一阶段VLM的JSON结果。

请先独立观察图片，再比较VLM结论。你的任务是：
1. 判断图片是否存在划痕。
2. 判断划痕是none、suspected、severe还是unknown。
3. 给出最多三条可以从图片直接看到的视觉证据。
4. 判断是否同意第一阶段VLM。
5. 给出建议动作，但不能声称机械臂已经执行。

动作规则：
- 无划痕：pass
- 划痕长度小于零件板宽度约35%，且未穿过安装孔或关键边缘：move_camera_for_reinspection
- 划痕达到零件板宽度约35%，或穿过安装孔、关键边缘：stop_and_diagnose
- 无法确认、证据不足或与VLM存在重要冲突：hold

只返回合法JSON，不要输出Markdown。格式：
{
  "agree_with_vlm": true,
  "defect_present": true,
  "severity": "suspected",
  "recommended_action": "move_camera_for_reinspection",
  "confidence": 0.82,
  "visual_evidence": ["灰色板中央存在短线状暗色区域"],
  "disagreement_reason": null
}
"""


class AgentVisualReview(BaseModel):
    """Agent图像复核结果。"""

    agree_with_vlm: bool
    defect_present: bool
    severity: Literal["none", "suspected", "severe", "unknown"]
    recommended_action: Literal[
        "pass",
        "move_camera_for_reinspection",
        "stop_and_diagnose",
        "hold",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    visual_evidence: list[str] = Field(min_length=1, max_length=3)
    disagreement_reason: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def validate_agreement(self):
        if not self.agree_with_vlm and not self.disagreement_reason:
            raise ValueError("不同意VLM时必须说明分歧原因")
        if self.agree_with_vlm:
            self.disagreement_reason = None
        return self


def review_image_with_agent(
    image_path: str | Path,
    vlm_action: dict[str, object],
) -> dict[str, object]:
    """把原图和VLM结果一同交给Agent进行第二阶段复核。"""

    settings = get_settings(require_api_key=True)
    model = os.getenv("DEEPSEEK_VLM_MODEL", "deepseek-flash").strip()
    client = OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=settings.timeout_seconds,
        max_retries=2,
    )
    data_url = image_to_data_url(image_path)
    vlm_json = json.dumps(vlm_action, ensure_ascii=False)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": REVIEW_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "第一阶段VLM结果如下，请独立看图后复核：" + vlm_json,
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
        max_tokens=700,
        stream=False,
        extra_body={"thinking": {"type": "disabled"}},
    )
    content = response.choices[0].message.content or ""
    if not content.strip():
        raise RuntimeError("Agent视觉复核返回空内容")

    review = AgentVisualReview.model_validate_json(content)
    logger.info(
        "Agent视觉复核完成：agree=%s, action=%s, confidence=%.2f",
        review.agree_with_vlm,
        review.recommended_action,
        review.confidence,
    )
    return review.model_dump()
