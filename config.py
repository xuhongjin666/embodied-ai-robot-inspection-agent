import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    timeout_seconds: float


def get_settings(require_api_key: bool = True) -> Settings:
    """读取 DeepSeek 配置，不在日志中输出密钥。"""

    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    base_url = os.getenv(
        "DEEPSEEK_BASE_URL",
        "https://api.deepseek.com",
    ).strip()
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip()

    try:
        timeout_seconds = float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60"))
    except ValueError as exc:
        raise ValueError("DEEPSEEK_TIMEOUT_SECONDS 必须是数字") from exc

    if require_api_key and not api_key:
        raise RuntimeError(
            "没有找到 DEEPSEEK_API_KEY，请先在项目根目录创建 .env 文件"
        )
    if not base_url.startswith("https://"):
        raise ValueError("DEEPSEEK_BASE_URL 必须使用 https://")
    if not model:
        raise ValueError("DEEPSEEK_MODEL 不能为空")
    if timeout_seconds <= 0:
        raise ValueError("DEEPSEEK_TIMEOUT_SECONDS 必须大于 0")

    return Settings(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout_seconds=timeout_seconds,
    )
