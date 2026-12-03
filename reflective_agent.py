"""带工具执行、误差检查和有限反思重试的LangGraph闭环。"""

import json
import logging
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field

from config import get_settings
from tools import fetch_repair_manual, scan_scratch_path
from visual_review import review_image_with_agent
from vlm_perception import analyze_image
from vision import create_sample_image


logger = logging.getLogger(__name__)
WorkflowStatus = Literal[
    "ready",
    "passed",
    "stopped",
    "held",
    "execution_failed",
    "success",
    "aborted",
    "failed",
]


class ReflectiveState(TypedDict, total=False):
    request: str
    image_path: str
    vlm_action: dict[str, Any]
    agent_review: dict[str, Any]
    action_params: dict[str, Any]
    tool_result: dict[str, Any]
    manual_result: dict[str, Any]
    execution_history: list[dict[str, Any]]
    reflection_history: list[dict[str, Any]]
    error_log: str
    report: str
    status: WorkflowStatus
    attempt: int
    max_attempts: int
    tolerance_mm: float
    simulate_failure_once: bool
    image_width: int
    image_height: int
    safety_approved: bool


class ReflectionDecision(BaseModel):
    """反思节点只允许生成有限范围内的重试参数。"""

    decision: Literal["retry", "abort"]
    delta_pixel_x: int = Field(default=0, ge=-20, le=20)
    delta_pixel_y: int = Field(default=0, ge=-20, le=20)
    sensor_standoff_mm: float = Field(default=50.0, ge=20.0, le=100.0)
    reason: str = Field(min_length=1, max_length=300)


REFLECTION_PROMPT = """你是工业机器人软件仿真的失败反思节点。
你只能根据上一次动作参数和错误日志决定安全重试或终止。

规则：
1. 只能输出JSON，不能输出Markdown。
2. decision只能是retry或abort。
3. 像素调整量必须在-20到20之间。
4. 复检距离必须在20到100毫米之间。
5. 不得绕过严重缺陷锁定，不得声称真实机械臂已经执行。
6. 如果错误涉及安全门控、碰撞风险或参数无法确认，必须abort。
7. 对普通逆运动学未收敛或定位误差过大，可以小幅调整复检距离后retry。

JSON示例：
{
  "decision": "retry",
  "delta_pixel_x": 0,
  "delta_pixel_y": 0,
  "sensor_standoff_mm": 60.0,
  "reason": "增加相机复检距离，重新求解逆运动学"
}
"""


def perceive_with_vlm(state: ReflectiveState) -> ReflectiveState:
    """让VLM读取图片并生成尚未批准的动作候选。"""

    try:
        image_path = Path(state["image_path"])
        with Image.open(image_path) as image:
            width, height = image.size
        action = analyze_image(image_path)
        return {
            "vlm_action": action,
            "image_width": width,
            "image_height": height,
            "attempt": 0,
            "reflection_history": [],
            "safety_approved": False,
        }
    except Exception as exc:
        logger.exception("VLM感知节点失败")
        return {"status": "failed", "error_log": f"VLM感知失败：{exc}"}


def agent_visual_review(state: ReflectiveState) -> ReflectiveState:
    """让Agent直接查看原图，并对第一阶段VLM结果进行复核。"""

    if state.get("status") == "failed":
        return {}
    try:
        review = review_image_with_agent(
            image_path=state["image_path"],
            vlm_action=state["vlm_action"],
        )
        return {"agent_review": review}
    except Exception as exc:
        logger.exception("Agent视觉复核节点失败")
        return {
            "status": "held",
            "safety_approved": False,
            "error_log": f"Agent视觉复核失败：{exc}",
        }


def safety_gate(state: ReflectiveState) -> ReflectiveState:
    """使用确定性规则审批VLM动作，反思节点无权绕过。"""

    if state.get("status") in {"failed", "held"}:
        return {"safety_approved": False}

    action = state.get("vlm_action", {})
    review = state.get("agent_review", {})
    action_type = action.get("action_type")
    confidence = float(action.get("perception", {}).get("confidence", 0.0))
    review_action = review.get("recommended_action")
    review_confidence = float(review.get("confidence", 0.0))
    pixel = action.get("target", {}).get("pixel")

    if (
        not review
        or not review.get("agree_with_vlm")
        or review_action != action_type
    ):
        return {
            "status": "held",
            "safety_approved": False,
            "error_log": "VLM与Agent视觉复核结论不一致，等待人工确认",
        }

    if min(confidence, review_confidence) < 0.55:
        return {
            "status": "held",
            "safety_approved": False,
            "error_log": "双阶段视觉置信度不足，等待人工确认",
        }

    if action_type == "pass":
        return {"status": "passed", "safety_approved": True}
    if action_type == "stop_and_diagnose":
        return {"status": "stopped", "safety_approved": False}
    if action_type == "hold":
        return {"status": "held", "safety_approved": False}
    if action_type != "move_camera_for_reinspection" or not pixel:
        return {
            "status": "failed",
            "safety_approved": False,
            "error_log": "动作类型或目标坐标不合法",
        }

    return {
        "status": "ready",
        "safety_approved": True,
        "action_params": {
            "pixel_x": int(pixel["x"]),
            "pixel_y": int(pixel["y"]),
            "sensor_standoff_mm": 50.0,
        },
    }


def route_after_safety(
    state: ReflectiveState,
) -> Literal["execute", "diagnose", "finish"]:
    if state.get("status") == "ready" and state.get("safety_approved"):
        return "execute"
    if state.get("status") == "stopped":
        return "diagnose"
    return "finish"


def diagnose_severe_defect(state: ReflectiveState) -> ReflectiveState:
    """严重缺陷只检索维修依据，不执行机械臂。"""

    try:
        result = fetch_repair_manual("严重划痕的停机、复检、返修和报废规范")
        return {"manual_result": result}
    except Exception as exc:
        logger.exception("严重缺陷手册检索失败")
        return {"manual_result": {"ok": False, "error": str(exc)}}


def execute_robot_tool(state: ReflectiveState) -> ReflectiveState:
    """执行软件机械臂工具，并把超差也视为失败。"""

    attempt = int(state.get("attempt", 0)) + 1
    params = state.get("action_params", {})
    tolerance_mm = float(state.get("tolerance_mm", 1.0))

    if state.get("simulate_failure_once") and attempt == 1:
        result: dict[str, Any] = {
            "ok": False,
            "executed": False,
            "position_error_mm": 12.0,
            "error": "模拟故障：首次逆运动学未收敛，定位误差12.0 mm",
        }
    else:
        result = scan_scratch_path(
            image_path=state["image_path"],
            sensor_standoff_mm=float(params["sensor_standoff_mm"]),
        )

    position_error = float(result.get("position_error_mm", float("inf")))
    success = bool(result.get("ok")) and position_error <= tolerance_mm
    execution_history = list(state.get("execution_history", []))
    execution_history.append(
        {
            "attempt": attempt,
            "action_params": dict(params),
            "success": success,
            "position_error_mm": position_error,
            "error": result.get("error"),
        }
    )
    if success:
        return {
            "attempt": attempt,
            "tool_result": result,
            "status": "success",
            "error_log": "",
            "execution_history": execution_history,
        }

    error = str(result.get("error") or f"定位误差{position_error:.3f} mm超过阈值")
    return {
        "attempt": attempt,
        "tool_result": result,
        "status": "execution_failed",
        "error_log": error,
        "execution_history": execution_history,
    }


def route_after_execution(
    state: ReflectiveState,
) -> Literal["reflect", "finish"]:
    if state.get("status") == "success":
        return "finish"
    if int(state.get("attempt", 0)) < int(state.get("max_attempts", 2)):
        return "reflect"
    return "finish"


def reflect_on_failure(state: ReflectiveState) -> ReflectiveState:
    """根据失败日志生成受限重试参数，不能直接执行动作。"""

    try:
        settings = get_settings(require_api_key=True)
        client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=2,
        )
        context = {
            "attempt": state.get("attempt"),
            "max_attempts": state.get("max_attempts"),
            "previous_action": state.get("action_params"),
            "tool_result": state.get("tool_result"),
            "error_log": state.get("error_log"),
        }
        response = client.chat.completions.create(
            model=settings.model,
            messages=[
                {"role": "system", "content": REFLECTION_PROMPT},
                {
                    "role": "user",
                    "content": "根据以下执行失败信息生成JSON反思结果："
                    + json.dumps(context, ensure_ascii=False),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=400,
            stream=False,
            extra_body={"thinking": {"type": "disabled"}},
        )
        content = response.choices[0].message.content or ""
        decision = ReflectionDecision.model_validate_json(content)
        history = list(state.get("reflection_history", []))
        history.append(decision.model_dump())

        if decision.decision == "abort":
            return {"status": "aborted", "reflection_history": history}

        params = state.get("action_params", {})
        pixel_x = max(
            0,
            min(
                int(state.get("image_width", 640)) - 1,
                int(params["pixel_x"]) + decision.delta_pixel_x,
            ),
        )
        pixel_y = max(
            0,
            min(
                int(state.get("image_height", 480)) - 1,
                int(params["pixel_y"]) + decision.delta_pixel_y,
            ),
        )
        return {
            "status": "ready",
            "reflection_history": history,
            "action_params": {
                "pixel_x": pixel_x,
                "pixel_y": pixel_y,
                "sensor_standoff_mm": decision.sensor_standoff_mm,
            },
        }
    except Exception as exc:
        logger.exception("反思节点失败")
        return {"status": "aborted", "error_log": f"反思失败：{exc}"}


def route_after_reflection(
    state: ReflectiveState,
) -> Literal["execute", "finish"]:
    return "execute" if state.get("status") == "ready" else "finish"


def finish_workflow(state: ReflectiveState) -> ReflectiveState:
    """使用确定性模板生成可审计报告。"""

    status = state.get("status", "failed")
    attempts = int(state.get("attempt", 0))
    reflections = state.get("reflection_history", [])
    result = state.get("tool_result", {})
    action = state.get("vlm_action", {})
    perception = action.get("perception", {})
    review = state.get("agent_review", {})
    execution_history = state.get("execution_history", [])
    manual_result = state.get("manual_result", {})
    action_labels = {
        "pass": "正常通过（pass）",
        "move_camera_for_reinspection": "机械臂二维相机复检（move_camera_for_reinspection）",
        "stop_and_diagnose": "停止并排障（stop_and_diagnose）",
        "hold": "等待人工确认（hold）",
    }
    severity_labels = {
        "none": "无缺陷（none）",
        "suspected": "疑似一般划痕（suspected）",
        "severe": "严重划痕（severe）",
        "unknown": "无法确认（unknown）",
    }
    status_labels = {
        "passed": "正常通过",
        "success": "复检定位成功",
        "stopped": "严重缺陷已锁定",
        "held": "等待人工确认",
        "execution_failed": "工具执行失败",
        "aborted": "反思终止",
        "failed": "流程失败",
    }
    safety_labels = {
        "passed": "允许工件通过；机械臂不动作",
        "success": "已批准机械臂执行二维相机复检定位",
        "stopped": "禁止机械臂动作，并进入维修排障",
        "held": "未批准动作，等待人工确认",
        "execution_failed": "暂停后续动作，等待反思或人工处理",
        "aborted": "停止重试，机械臂不再动作",
        "failed": "未批准任何机械臂动作",
    }
    action_type = str(action.get("action_type", ""))
    severity = str(perception.get("severity", "unknown"))
    action_params = state.get("action_params") or "无（不需要机械臂动作）"
    position_error = result.get("position_error_mm")
    error_text = (
        f"{float(position_error):.3f} mm"
        if isinstance(position_error, (int, float))
        else "未执行"
    )
    report = (
        "## VLM原始判断\n\n"
        f"1. 动作候选：{action_labels.get(action_type, action_type or '无')}\n"
        f"2. 缺陷等级：{severity_labels.get(severity, severity)}\n"
        f"3. 置信度：{perception.get('confidence', '未知')}\n"
        f"4. 判断理由：{perception.get('reason', '无')}\n\n"
        "## Agent图像复核\n\n"
        f"1. 是否同意VLM：{'同意' if review.get('agree_with_vlm') else '不同意或未完成'}\n"
        f"2. 复核等级：{severity_labels.get(str(review.get('severity', 'unknown')), review.get('severity', '未知'))}\n"
        f"3. 建议动作：{action_labels.get(str(review.get('recommended_action', '')), review.get('recommended_action', '未知'))}\n"
        f"4. 复核置信度：{review.get('confidence', '未知')}\n"
        f"5. 视觉证据：{'；'.join(review.get('visual_evidence', [])) or '无'}\n"
        f"6. 分歧说明：{review.get('disagreement_reason') or '无分歧'}\n\n"
        "## 闭环执行结果\n\n"
        f"1. 最终状态：{status_labels.get(status, status)}\n"
        f"2. 工具执行次数：{attempts}\n"
        f"3. 反思次数：{len(reflections)}\n"
        f"4. 最终动作参数：{action_params}\n"
        f"5. 最终定位误差：{error_text}\n\n"
        "## 安全说明\n\n"
        f"1. 安全决策：{safety_labels.get(status, '未批准任何机械臂动作')}\n"
        "2. 本次为纯软件仿真，不代表真实机械臂动作。"
    )
    if execution_history:
        report += "\n\n## 执行与反思轨迹\n"
        for item in execution_history:
            report += (
                f"\n{item['attempt']}. 参数={item['action_params']}，"
                f"成功={item['success']}，误差={item['position_error_mm']} mm，"
                f"错误={item.get('error')}"
            )
    if result.get("scan_point_count"):
        report += (
            "\n\n## 连续扫描指标\n\n"
            f"1. 扫描点数量：{result.get('scan_point_count')}\n"
            f"2. 路径RMSE：{float(result.get('path_rmse_mm', 0.0)):.3f} mm\n"
            f"3. 最大位置误差：{float(result.get('max_position_error_mm', 0.0)):.3f} mm\n"
            f"4. 最大关节速度：{float(result.get('max_joint_speed_rad_s', 0.0)):.3f} rad/s\n"
            f"5. 最小雅可比奇异值：{float(result.get('minimum_jacobian_singular_value', 0.0)):.5f}\n"
            f"6. 最大姿态漂移：{float(result.get('max_orientation_drift_deg', 0.0)):.3f}°\n"
            f"7. 规划扫描时间：{float(result.get('planned_duration_s', 0.0)):.2f} s"
        )
    if manual_result:
        matches = manual_result.get("matches", [])
        title = matches[0].get("title", "未命中") if matches else "未命中"
        report += (
            "\n\n## 手册检索结果\n\n"
            f"1. 检索成功：{manual_result.get('ok', False)}\n"
            f"2. 首条命中：{title}\n"
            "3. 严重缺陷状态禁止机械臂移动。"
        )
    if state.get("error_log"):
        report += f"\n3. 最后错误：{state['error_log']}"
    return {"report": report}


def build_reflective_graph():
    """构建VLM、工具执行、反思和有限重试闭环。"""

    builder = StateGraph(ReflectiveState)
    builder.add_node("vlm_perception", perceive_with_vlm)
    builder.add_node("agent_visual_review", agent_visual_review)
    builder.add_node("safety_gate", safety_gate)
    builder.add_node("diagnose", diagnose_severe_defect)
    builder.add_node("execute_tool", execute_robot_tool)
    builder.add_node("reflect", reflect_on_failure)
    builder.add_node("finish", finish_workflow)

    builder.add_edge(START, "vlm_perception")
    builder.add_edge("vlm_perception", "agent_visual_review")
    builder.add_edge("agent_visual_review", "safety_gate")
    builder.add_conditional_edges(
        "safety_gate",
        route_after_safety,
        {"execute": "execute_tool", "diagnose": "diagnose", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "execute_tool",
        route_after_execution,
        {"reflect": "reflect", "finish": "finish"},
    )
    builder.add_conditional_edges(
        "reflect",
        route_after_reflection,
        {"execute": "execute_tool", "finish": "finish"},
    )
    builder.add_edge("diagnose", "finish")
    builder.add_edge("finish", END)
    return builder.compile()


def run_reflective_workflow(
    image_path: str,
    simulate_failure_once: bool = False,
) -> ReflectiveState:
    """运行一次闭环，simulate_failure_once用于演示反思节点。"""

    graph = build_reflective_graph()
    return graph.invoke(
        {
            "request": "检测缺陷并执行二维相机复检定位",
            "image_path": image_path,
            "attempt": 0,
            "max_attempts": 2,
            "tolerance_mm": 1.0,
            "simulate_failure_once": simulate_failure_once,
            "reflection_history": [],
            "execution_history": [],
        }
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    demo_image = create_sample_image(
        "data/reflection_demo_repairable.png",
        severity="repairable",
    )
    final_state = run_reflective_workflow(
        str(demo_image),
        simulate_failure_once=True,
    )
    print(final_state["report"])
    print("\n反思历史：")
    print(json.dumps(final_state.get("reflection_history", []), ensure_ascii=False, indent=2))
