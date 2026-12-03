import json
import logging
import re
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from config import get_settings
from tools import TOOL_SCHEMAS, call_tool
from vision import detect_scratch


logger = logging.getLogger(__name__)

Route = Literal["diagnose", "execute", "no_defect", "error"]
NextAfterModel = Literal["execute_tools", "finish", "error"]


class AgentState(TypedDict, total=False):
    request: str
    image_path: str
    vision_result: dict[str, object]
    route: Route
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, object]]
    reply: str
    error: str | None
    llm_round: int


SYSTEM_PROMPT = """你是工业机器人视觉伺服与排障 Agent。
你只能依据视觉检测结果和工具返回值作答，不能伪造工具执行结果。

业务规则：
1. severe 表示严重划痕：必须检索维修手册，禁止移动机械臂。
2. repairable 表示需要二次复检：调用机械臂工具，让末端激光轮廓传感器移动到缺陷上方的复检位。
3. 工具执行后，用中文输出简洁、可追溯的诊断报告。
4. 这是纯软件仿真；不得声称真实机械臂已经动作。
5. 机械臂工具当前只模拟传感器定位，不得声称已经得到真实深度或宽度数据。
6. 大标题本身不得编号；每个大标题下的内容必须拆成1.、2.、3.形式。

最终报告必须严格使用以下结构，不得合并成一个总列表：
## 诊断结果
至少列出缺陷类型、严重程度、坐标和长度。
## 手册检索结果
列出命中文档和关键处理要求；若未检索则说明原因。
## 执行结果
列出实际调用的工具、机械臂是否移动和软件仿真状态。
## 风险提示
至少列出两项风险。
## 下一步建议
至少列出三项具体建议。

每个标题下面只能使用数字编号，不要使用圆点或短横线。
"""


def prepare_request(state: AgentState) -> AgentState:
    """检查用户任务和图片路径。"""

    try:
        raw_request = state.get("request", "")
        if not isinstance(raw_request, str):
            raise TypeError("request 必须是字符串")

        request = raw_request.strip()
        if not request:
            raise ValueError("任务内容不能为空")

        image_path = str(state.get("image_path", "")).strip()
        logger.info("收到任务：%s", request)
        return {
            "request": request,
            "image_path": image_path,
            "messages": [],
            "pending_tool_calls": [],
            "tool_results": [],
            "llm_round": 0,
            "error": None,
        }

    except (TypeError, ValueError) as exc:
        logger.warning("任务输入错误：%s", exc)
        return {"route": "error", "error": str(exc)}
    except Exception as exc:
        logger.exception("任务输入处理失败")
        return {"route": "error", "error": f"任务输入处理失败：{exc}"}


def perceive_defect(state: AgentState) -> AgentState:
    """读取用户上传或明确选择的演示图片。"""

    if state.get("error"):
        return {"route": "error"}

    try:
        image_path_text = state.get("image_path", "")
        if not image_path_text:
            raise ValueError("未提供待检测图片，请上传图片或明确选择演示图片")
        image_path = Path(image_path_text)

        result_path = Path("outputs") / f"{image_path.stem}_detection.png"
        result = detect_scratch(image_path, result_path=result_path)
        logger.info("视觉节点完成：%s", result)
        return {
            "image_path": str(image_path),
            "vision_result": result,
        }

    except Exception as exc:
        logger.exception("视觉节点执行失败")
        return {"route": "error", "error": f"视觉检测失败：{exc}"}


def decide_route(state: AgentState) -> AgentState:
    """根据视觉结果选择维修诊断或机械臂执行分支。"""

    try:
        if state.get("error"):
            return {"route": "error"}

        result = state.get("vision_result", {})
        if not result.get("detected"):
            route: Route = "no_defect"
        elif result.get("severity") == "severe":
            route = "diagnose"
        elif result.get("severity") == "repairable":
            route = "execute"
        else:
            raise ValueError(f"未知缺陷等级：{result.get('severity')}")

        logger.info("状态机路由：%s", route)
        return {"route": route}

    except Exception as exc:
        logger.exception("缺陷路由失败")
        return {"route": "error", "error": f"缺陷路由失败：{exc}"}


def select_route(state: AgentState) -> Route:
    route = state.get("route", "error")
    if route not in {"diagnose", "execute", "no_defect", "error"}:
        return "error"
    return cast(Route, route)


def _tool_schema(tool_name: str) -> dict[str, object]:
    for schema in TOOL_SCHEMAS:
        if schema["function"]["name"] == tool_name:
            return schema
    raise ValueError(f"没有找到工具 Schema：{tool_name}")


def _initial_messages(state: AgentState) -> list[dict[str, Any]]:
    vision_json = json.dumps(
        state.get("vision_result", {}),
        ensure_ascii=False,
        indent=2,
    )
    user_content = (
        f"用户任务：{state.get('request', '')}\n"
        f"视觉检测结果：\n{vision_json}\n"
        f"状态机分支：{state.get('route', '')}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _assistant_message(message: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assistant: dict[str, Any] = {
        "role": "assistant",
        "content": message.content,
    }
    pending: list[dict[str, Any]] = []

    if message.tool_calls:
        serialized_calls = []
        for call in message.tool_calls:
            item = {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            serialized_calls.append(item)
            pending.append(item)
        assistant["tool_calls"] = serialized_calls

    return assistant, pending


def call_deepseek(state: AgentState) -> AgentState:
    """调用 DeepSeek；首轮强制选择业务分支要求的工具。"""

    try:
        settings = get_settings(require_api_key=True)
        messages = list(state.get("messages") or _initial_messages(state))
        has_tool_result = bool(state.get("tool_results"))

        request: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "stream": False,
            "temperature": 0.1,
            "extra_body": {"thinking": {"type": "disabled"}},
        }

        if has_tool_result:
            request["tools"] = TOOL_SCHEMAS
            request["tool_choice"] = "none"
        else:
            required_tool = (
                "fetch_repair_manual"
                if state.get("route") == "diagnose"
                else "move_robot_arm"
            )
            request["tools"] = [_tool_schema(required_tool)]
            request["tool_choice"] = {
                "type": "function",
                "function": {"name": required_tool},
            }

        client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=2,
        )
        response = client.chat.completions.create(**request)
        message = response.choices[0].message
        assistant, pending = _assistant_message(message)
        messages.append(assistant)

        logger.info(
            "DeepSeek 节点完成：model=%s, tool_calls=%d",
            settings.model,
            len(pending),
        )
        return {
            "messages": messages,
            "pending_tool_calls": pending,
            "reply": message.content or "",
            "llm_round": int(state.get("llm_round", 0)) + 1,
        }

    except AuthenticationError:
        logger.exception("DeepSeek API 密钥无效")
        return {"error": "DeepSeek API 密钥无效，请检查 .env 文件"}
    except RateLimitError:
        logger.exception("DeepSeek API 请求受限")
        return {"error": "DeepSeek API 请求受限，请检查余额或稍后重试"}
    except APIConnectionError:
        logger.exception("无法连接 DeepSeek API")
        return {"error": "无法连接 DeepSeek API，请检查网络"}
    except APIStatusError as exc:
        logger.exception("DeepSeek API 返回错误")
        return {"error": f"DeepSeek API 返回 {exc.status_code} 错误"}
    except Exception as exc:
        logger.exception("DeepSeek 节点执行失败")
        return {"error": f"DeepSeek 节点执行失败：{exc}"}


def select_after_model(state: AgentState) -> NextAfterModel:
    if state.get("error"):
        return "error"
    if state.get("pending_tool_calls"):
        return "execute_tools"
    return "finish"


def execute_tools(state: AgentState) -> AgentState:
    """解析模型生成的参数，执行本地工具并回传结果。"""

    try:
        messages = list(state.get("messages", []))
        results = list(state.get("tool_results", []))
        route = state.get("route")

        for tool_call in state.get("pending_tool_calls", []):
            function = tool_call.get("function", {})
            tool_name = str(function.get("name", ""))
            raw_arguments = str(function.get("arguments", "{}"))

            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                raise ValueError(f"工具参数不是有效 JSON：{raw_arguments}") from exc
            if not isinstance(arguments, dict):
                raise TypeError("工具参数必须是 JSON 对象")

            if route == "diagnose" and tool_name == "move_robot_arm":
                raise PermissionError("严重缺陷状态禁止移动机械臂")
            if route == "execute" and tool_name != "move_robot_arm":
                raise PermissionError("可修复分支当前只允许调用机械臂工具")

            result = call_tool(tool_name, arguments)
            result_record = {
                "tool_name": tool_name,
                "arguments": arguments,
                "result": result,
            }
            results.append(result_record)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
            logger.info("工具节点完成：%s", tool_name)

        return {
            "messages": messages,
            "tool_results": results,
            "pending_tool_calls": [],
        }

    except (TypeError, ValueError, PermissionError) as exc:
        logger.warning("工具调用被拒绝：%s", exc)
        return {"error": str(exc), "pending_tool_calls": []}
    except Exception as exc:
        logger.exception("工具执行节点失败")
        return {"error": f"工具执行节点失败：{exc}", "pending_tool_calls": []}


def no_defect_reply(state: AgentState) -> AgentState:
    return {
        "reply": "视觉检测未发现划痕，本轮不调用维修或机械臂工具。",
    }


def number_markdown_lists(text: str) -> str:
    """保留报告大标题，并在每个标题内独立编号。"""

    output: list[str] = []
    number = 0
    section_titles = {
        "诊断结果": "诊断结果",
        "手册检索": "手册检索结果",
        "手册检索结果": "手册检索结果",
        "执行结果": "执行结果",
        "风险": "风险提示",
        "风险提示": "风险提示",
        "下一步建议": "下一步建议",
        "机械臂状态": "机械臂状态",
    }
    for line in text.splitlines():
        stripped = line.strip()
        heading = re.match(r"^#{1,6}\s+(.+?)\s*$", stripped)
        if heading:
            title = heading.group(1).replace("**", "").rstrip("：:")
            output.append(f"## {title}")
            number = 0
            continue

        match = re.match(r"^(\s*)(?:\d+[.、)]|[-*+•●▪◦·])\s+(.+)$", line)
        content = match.group(2).strip() if match else stripped
        plain_content = content.replace("**", "")
        title_match = re.match(r"^([^：:]+)[：:]\s*(.*)$", plain_content)
        if title_match and title_match.group(1).strip() in section_titles:
            raw_title = title_match.group(1).strip()
            title = section_titles[raw_title]
            detail = title_match.group(2).strip()
            if output and output[-1] != "":
                output.append("")
            output.append(f"## {title}")
            number = 0
            if detail:
                number = 1
                output.extend(["", f"1. {detail}"])
        elif match:
            number += 1
            output.append(f"{match.group(1)}{number}. {match.group(2)}")
        else:
            output.append(line)
    return "\n".join(output)


def finish_reply(state: AgentState) -> AgentState:
    reply = str(state.get("reply", "")).strip()
    if not reply:
        reply = "流程已经执行完成，但模型没有返回文字报告。"
    return {"reply": number_markdown_lists(reply)}


def error_reply(state: AgentState) -> AgentState:
    error = state.get("error") or "未知错误"
    return {"reply": f"流程执行失败：{error}"}


def build_graph():
    """构建感知、决策、工具执行和报告生成闭环。"""

    try:
        builder = StateGraph(AgentState)
        builder.add_node("prepare_request", prepare_request)
        builder.add_node("perceive_defect", perceive_defect)
        builder.add_node("decide_route", decide_route)
        builder.add_node("call_deepseek", call_deepseek)
        builder.add_node("execute_tools", execute_tools)
        builder.add_node("no_defect_reply", no_defect_reply)
        builder.add_node("finish_reply", finish_reply)
        builder.add_node("error_reply", error_reply)

        builder.add_edge(START, "prepare_request")
        builder.add_edge("prepare_request", "perceive_defect")
        builder.add_edge("perceive_defect", "decide_route")
        builder.add_conditional_edges(
            "decide_route",
            select_route,
            {
                "diagnose": "call_deepseek",
                "execute": "call_deepseek",
                "no_defect": "no_defect_reply",
                "error": "error_reply",
            },
        )
        builder.add_conditional_edges(
            "call_deepseek",
            select_after_model,
            {
                "execute_tools": "execute_tools",
                "finish": "finish_reply",
                "error": "error_reply",
            },
        )
        builder.add_edge("execute_tools", "call_deepseek")
        builder.add_edge("no_defect_reply", END)
        builder.add_edge("finish_reply", END)
        builder.add_edge("error_reply", END)

        logger.info("完整 LangGraph 状态机编译成功")
        return builder.compile()

    except Exception as exc:
        logger.exception("LangGraph 状态机编译失败")
        raise RuntimeError(f"LangGraph 状态机编译失败：{exc}") from exc
