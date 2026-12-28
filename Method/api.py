"""在其他文件中使用 from api import llm，调用 llm("你好") 即可得到回复。"""

import os
from functools import cache
from pathlib import Path

from dotenv import dotenv_values
from together import Together

MODEL = os.getenv("TOGETHER_MODEL")


@cache
def _client() -> Together:
    key = os.getenv("TOGETHER_API_KEY") or dotenv_values(
        Path(__file__).resolve().parents[1].joinpath(".env")
    ).get("TOGETHER_API_KEY")
    if not key:
        raise RuntimeError("请在环境变量或 项目根目录的 .env 中设置 TOGETHER_API_KEY")
    return Together(api_key=key)


def llm(prompt: str | list[dict], **kwargs) -> str:
    """传入问题或多轮消息列表，返回回复文本。可选参数包括 temperature 和 max_tokens。"""
    if not MODEL:
        raise RuntimeError("Set TOGETHER_MODEL before labeling")
    messages = (
        [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    )
    response = _client().chat.completions.create(
        model=MODEL, messages=messages, stream=False, **kwargs
    )
    return response.choices[0].message.content or ""
