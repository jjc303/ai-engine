"""AI 引擎 Prompt 模板统一导出。"""

from prompts.chat import build_chat_prompt
from prompts.grading import build_code_grading_prompt, build_text_grading_prompt
from prompts.ocr import build_ocr_prompt

__all__ = [
    "build_chat_prompt",
    "build_code_grading_prompt",
    "build_ocr_prompt",
    "build_text_grading_prompt",
]
