"""命令行演示入口。

网页演示请运行 ``python -m streamlit run app.py``。
"""

import logging
import sys
from pathlib import Path

from config import get_settings
from conversation import ConversationAgent
from vision import create_sample_image


logger = logging.getLogger(__name__)
SCENE_ALIASES = {
    "正常": "no_defect",
    "无缺陷": "no_defect",
    "一般": "repairable",
    "可复检": "repairable",
    "严重": "severe",
}


def configure_logging() -> None:
    """同时写控制台和本地日志；文件失败时仍可继续运行。"""

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    try:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        handlers.append(logging.FileHandler(log_dir / "app.log", encoding="utf-8"))
    except OSError as exc:
        print(f"日志文件创建失败，仅使用控制台日志：{exc}")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def main() -> None:
    configure_logging()
    try:
        settings = get_settings(require_api_key=True)
        agent = ConversationAgent()
    except Exception as exc:
        logger.exception("程序启动失败")
        print(f"启动失败：{exc}\n请检查.env中的DeepSeek配置。")
        return

    scene = "repairable"
    image_path = str(create_sample_image("data/cli_scene.png", severity=scene))
    last_result = None
    history: list[dict[str, object]] = []

    print("=" * 62)
    print("工业机器人二维视觉缺陷诊断与安全复检定位 Agent——金洪旭")
    print(f"DeepSeek模型：{settings.model}")
    print("输入：开始检测 / 开始反思测试 / 场景 正常|一般|严重 / 退出")
    print("当前演示场景：一般划痕")
    print("=" * 62)

    while True:
        try:
            request = input("\n你：").strip()
            if not request:
                print("Agent：请输入内容。")
                continue
            if request.lower() in {"exit", "quit", "q", "退出", "退出程序"}:
                print("Agent：程序已退出，本轮未再调用任何工具。")
                break

            if request.startswith("场景 "):
                requested_scene = request[3:].strip()
                selected = SCENE_ALIASES.get(requested_scene)
                if selected is None:
                    print("Agent：可选场景是正常、一般、严重。")
                    continue
                scene = selected
                image_path = str(create_sample_image("data/cli_scene.png", severity=scene))
                print(f"Agent：已切换到{requested_scene}场景，请输入“开始检测”。")
                continue

            response = agent.respond(request, image_path, last_result, history)
            result = response.get("result")
            if isinstance(result, dict):
                last_result = result
            reply = str(response.get("reply", "没有生成回复。"))
            print(f"Agent：{reply}")
            history.extend(
                [
                    {"role": "user", "content": request},
                    {"role": "assistant", "content": reply},
                ]
            )
        except KeyboardInterrupt:
            print("\nAgent：程序已退出。")
            break
        except Exception as exc:
            logger.exception("本轮处理失败")
            print(f"Agent：处理失败：{exc}")


if __name__ == "__main__":
    main()
