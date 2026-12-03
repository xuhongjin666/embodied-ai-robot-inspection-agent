"""面向操作人员的对话 Agent，不让普通追问重复执行工业流程。"""

import json
import logging
from typing import Any

from openai import APIConnectionError, AuthenticationError, OpenAI, RateLimitError

from config import get_settings
from reflective_agent import run_reflective_workflow
from tools import call_tool


logger = logging.getLogger(__name__)
INSPECTION_COMMANDS = {"开始检测", "检测", "重新检测", "开始复检"}
REFLECTION_COMMANDS = {"开始反思测试", "反思测试", "模拟失败测试"}

DIALOGUE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_inspection",
            "description": "用户明确要求检测当前图片或运行当前演示场景时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "simulate_failure_once": {
                        "type": "boolean",
                        "description": "只有用户明确要求反思或失败演示时才设为true",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_repair_manual",
            "description": "用户询问缺陷处理规范、维修手册或处置依据时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "需要检索的维修问题"}
                },
                "required": ["query"],
            },
        },
    },
]

DIALOGUE_PROMPT = """你是工业机器人二维视觉缺陷系统的操作员对话 Agent。
你可以介绍系统、启动检测、解释上一轮检测结果、检索维修手册，并说明机械臂为何动作或保持原位。
只有用户要求检测时才调用 run_inspection；普通追问不得重复检测或移动机械臂。
只有用户明确要求反思测试或模拟失败时，simulate_failure_once才允许为true。
需要维修规范时调用 fetch_repair_manual。回答必须依据提供的运行上下文和工具结果。
不得声称二维图片测得划痕深度，不得声称软件仿真代表真实机械臂动作。
严重缺陷的机械臂锁定是代码级规则，不能建议绕过。
使用简洁中文回答，每个大标题下的条目使用数字序号。
"""


class ConversationAgent:
    """在自然语言对话与确定性的 LangGraph 工业流程之间做协调。"""

    def __init__(self) -> None:
        settings = get_settings(require_api_key=True)
        self.model = settings.model
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=2,
        )

    def _context(self, last_result: dict[str, Any] | None) -> str:
        if not last_result:
            return "当前还没有运行过检测。"
        useful = {
            "status": last_result.get("status"),
            "vlm_action": last_result.get("vlm_action"),
            "agent_review": last_result.get("agent_review"),
            "tool_result": last_result.get("tool_result"),
            "manual_result": last_result.get("manual_result"),
            "execution_history": last_result.get("execution_history", []),
            "reflection_history": last_result.get("reflection_history", []),
            "report": last_result.get("report", ""),
        }
        return json.dumps(useful, ensure_ascii=False)

    def _run_inspection(
        self,
        image_path: str,
        simulate_failure_once: bool = False,
    ) -> dict[str, Any]:
        result = run_reflective_workflow(
            image_path=image_path,
            simulate_failure_once=simulate_failure_once,
        )
        return {"reply": result.get("report", "检测完成，但没有生成报告。"), "result": result}

    def respond(
        self,
        request: str,
        image_path: str,
        last_result: dict[str, Any] | None,
        history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """决定运行工业流程、检索手册，或只回答上下文问题。"""

        request = request.strip()
        normalized = request.lower().rstrip("。.!！")
        if normalized in REFLECTION_COMMANDS:
            return self._run_inspection(image_path, simulate_failure_once=True)
        if normalized in INSPECTION_COMMANDS:
            return self._run_inspection(image_path, simulate_failure_once=False)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": DIALOGUE_PROMPT},
            {"role": "system", "content": "上一轮运行上下文：" + self._context(last_result)},
        ]
        for item in history[-8:]:
            if item.get("role") in {"user", "assistant"}:
                messages.append({"role": item["role"], "content": str(item.get("content", ""))})
        messages.append({"role": "user", "content": request})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=DIALOGUE_TOOLS,
                tool_choice="auto",
                temperature=0.1,
                stream=False,
                extra_body={"thinking": {"type": "disabled"}},
            )
            message = response.choices[0].message
            if not message.tool_calls:
                return {"reply": message.content or "我暂时无法生成回答。", "result": None}

            call = message.tool_calls[0]
            arguments = json.loads(call.function.arguments or "{}")
            if call.function.name == "run_inspection":
                simulate_failure = bool(arguments.get("simulate_failure_once", False))
                return self._run_inspection(image_path, simulate_failure)
            if call.function.name != "fetch_repair_manual":
                raise ValueError(f"不允许的对话工具：{call.function.name}")

            query = str(arguments.get("query", request))
            tool_result = call_tool("fetch_repair_manual", {"query": query})
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                }
            )
            final_response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=DIALOGUE_TOOLS,
                tool_choice="none",
                temperature=0.1,
                stream=False,
                extra_body={"thinking": {"type": "disabled"}},
            )
            reply = final_response.choices[0].message.content or "手册检索完成。"
            return {"reply": reply, "result": None}

        except AuthenticationError:
            logger.exception("对话 Agent 的 DeepSeek 密钥无效")
            return {"reply": "DeepSeek API 密钥无效，请检查 .env。", "result": None}
        except RateLimitError:
            logger.exception("对话 Agent 请求受限")
            return {"reply": "DeepSeek 请求受限，请检查余额或稍后重试。", "result": None}
        except APIConnectionError:
            logger.exception("对话 Agent 无法连接 DeepSeek")
            return {"reply": "当前无法连接 DeepSeek，请检查网络。", "result": None}
        except Exception as exc:
            logger.exception("对话 Agent 处理失败")
            return {"reply": f"对话处理失败：{exc}", "result": None}
