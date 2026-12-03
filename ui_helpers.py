"""Streamlit 页面使用的图片准备与结果渲染函数。"""

from pathlib import Path
from typing import Any

import streamlit as st

from agent import number_markdown_lists
from vision import create_sample_image


DEMO_MODES = {
    "无划痕：正常通过": "no_defect",
    "一般划痕：机械臂复检定位": "repairable",
    "严重划痕：RAG 排障并锁定机械臂": "severe",
}


def prepare_image(uploaded: Any, demo_mode: str) -> str:
    """保存上传图片，或按用户明确选择生成演示图片。"""

    if uploaded is not None:
        suffix = Path(uploaded.name).suffix.lower()
        image_path = Path("data") / f"uploaded_part{suffix}"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(uploaded.getbuffer())
        return str(image_path)

    severity = DEMO_MODES.get(demo_mode)
    if severity is None:
        raise ValueError("请选择有效的演示场景，或上传自己的零件图片。")

    image_path = Path("data") / f"demo_{severity}.png"
    return str(create_sample_image(image_path, severity=severity))


def render_message(message: dict[str, Any]) -> None:
    """渲染对话、当前检测图和本轮机械臂状态。"""

    with st.chat_message(message["role"]):
        st.markdown(number_markdown_lists(message["content"]))
        result = message.get("result")
        if not result:
            return

        if result.get("vlm_action"):
            _render_reflective_result(result)
            return

        tool_results = result.get("tool_results", [])
        tools = [item.get("tool_name", "未知工具") for item in tool_results]
        vision = result.get("vision_result", {})
        st.caption("工具调用：" + ("、".join(tools) or "无"))

        result_image = vision.get("result_image")
        if result_image and Path(result_image).exists():
            st.image(result_image, caption="本轮划痕检测结果")

        robot_results = [
            item.get("result", {})
            for item in tool_results
            if item.get("tool_name") == "move_robot_arm"
        ]
        for robot_result in robot_results:
            path_image = robot_result.get("path_image")
            if path_image and Path(path_image).exists():
                st.image(path_image, caption="划痕中心线与等间距扫描点")
            image_path = robot_result.get("simulation_image")
            if image_path and Path(image_path).exists():
                st.image(
                    image_path,
                    caption="开源UR5e MuJoCo复检定位场景",
                )
                st.caption(
                    "定位误差："
                    f"{float(robot_result.get('position_error_mm', 0.0)):.2f} mm"
                    "｜渲染后端："
                    f"{robot_result.get('visual_backend', 'unknown')}"
                )

        if result.get("route") == "diagnose":
            st.info("机械臂状态：严重缺陷安全门控已锁定，机械臂保持原位。")


def _render_reflective_result(result: dict[str, Any]) -> None:
    """展示VLM、安全门控、执行失败、反思和重试轨迹。"""

    image_path = result.get("image_path")
    if image_path and Path(image_path).exists():
        st.image(image_path, caption="VLM输入图片", width=640)

    tool_result = result.get("tool_result", {})
    path_image = tool_result.get("path_image")
    if path_image and Path(path_image).exists():
        st.image(path_image, caption="划痕中心线与等间距扫描轨迹")

    robot_image = tool_result.get("simulation_image")
    if robot_image and Path(robot_image).exists():
        st.image(robot_image, caption="开源UR5e沿划痕连续复检动画")
        st.caption(
            f"扫描点：{int(tool_result.get('scan_point_count', 0))}"
            "｜路径RMSE："
            f"{float(tool_result.get('path_rmse_mm', 0.0)):.3f} mm"
            "｜最大误差："
            f"{float(tool_result.get('max_position_error_mm', 0.0)):.3f} mm"
            "｜最大关节速度："
            f"{float(tool_result.get('max_joint_speed_rad_s', 0.0)):.3f} rad/s"
        )

    if result.get("status") == "stopped":
        st.info("安全门控：严重缺陷已锁定机械臂，并完成维修手册检索。")

    status = result.get("status")
    status_labels = {
        "passed": "正常通过；机械臂不动作",
        "success": "复检定位成功",
        "stopped": "严重缺陷锁定；机械臂禁止动作",
        "held": "等待人工确认",
        "aborted": "已停止重试",
        "failed": "流程失败",
    }
    trace: dict[str, Any] = {"流程结果": status_labels.get(status, status)}
    if result.get("agent_review"):
        trace["Agent图像复核"] = result["agent_review"]
    if result.get("execution_history"):
        trace["执行历史"] = result["execution_history"]
    if result.get("reflection_history"):
        trace["反思历史"] = result["reflection_history"]
    if result.get("manual_result"):
        trace["手册检索"] = result["manual_result"]

    with st.expander("查看LangGraph执行与反思轨迹", expanded=False):
        st.json(trace)
