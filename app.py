"""Streamlit演示界面。"""

import logging

import streamlit as st

from config import get_settings
from conversation import ConversationAgent
from ui_helpers import DEMO_MODES, prepare_image, render_message


logger = logging.getLogger(__name__)
EXIT_COMMANDS = {"退出", "退出程序", "结束", "exit", "quit", "q"}
WELCOME = (
    "你好。选择左侧场景或上传图片，然后输入“开始检测”。"
    "一般划痕场景还可以输入“开始反思测试”，查看失败后的重试过程。"
)


@st.cache_resource
def get_agent() -> ConversationAgent:
    return ConversationAgent()


def reset_session() -> None:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME}]
    st.session_state.last_result = None
    st.session_state.stopped = False


def append_message(role: str, content: str, result=None) -> None:
    message = {"role": role, "content": content}
    if result is not None:
        message["result"] = result
    st.session_state.messages.append(message)


st.set_page_config(
    page_title="二维视觉缺陷诊断 Agent——金洪旭",
    page_icon="🦾",
    layout="wide",
)
st.title("工业机器人二维视觉缺陷诊断与安全复检定位 Agent——金洪旭")

settings = get_settings(require_api_key=False)
if settings.api_key:
    st.sidebar.success(f"DeepSeek 已配置：{settings.model}")
else:
    st.sidebar.error("请先配置 .env")

demo_mode = st.sidebar.radio("演示场景（三选一）", list(DEMO_MODES))
uploaded = st.sidebar.file_uploader(
    "可选：上传自己的零件图片",
    type=["png", "jpg", "jpeg"],
)
st.sidebar.caption("上传图片后，系统优先使用上传图片。")

if "messages" not in st.session_state:
    reset_session()
if st.sidebar.button("清空并重新开始", width="stretch"):
    reset_session()
    st.rerun()

for message in st.session_state.messages:
    render_message(message)

if st.session_state.stopped:
    st.info("当前会话已退出。单击左侧“清空并重新开始”可以重新运行。")

prompt = st.chat_input(
    "输入“开始检测”或“开始反思测试”",
    disabled=st.session_state.stopped,
)
if prompt:
    append_message("user", prompt)
    normalized = prompt.strip().lower().rstrip("。.!！")

    if normalized in EXIT_COMMANDS:
        append_message(
            "assistant",
            "会话已退出，本轮没有再调用视觉、RAG或机械臂工具。",
        )
        st.session_state.stopped = True
        st.rerun()

    try:
        image_path = prepare_image(uploaded, demo_mode)
        with st.spinner("Agent 正在处理……"):
            response = get_agent().respond(
                request=prompt,
                image_path=image_path,
                last_result=st.session_state.last_result,
                history=st.session_state.messages[:-1],
            )

        result = response.get("result")
        if result:
            st.session_state.last_result = result
        append_message("assistant", response["reply"], result)
        st.rerun()
    except ValueError as exc:
        append_message("assistant", str(exc))
        st.rerun()
    except Exception as exc:
        logger.exception("Streamlit流程执行失败")
        st.error(f"流程执行失败：{exc}")
