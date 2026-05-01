"""difficulty 学科路由与学科专属规则。"""

from __future__ import annotations

import re
from typing import Callable, Optional

from models.difficulty.feature_config import (
    DIFFICULTY_CERTAINTY_WORDS,
    DIFFICULTY_DATA_STRUCTURE_TYPE_ALIASES,
    DIFFICULTY_MATH_ABSTRACT_CORE_WORDS,
    DIFFICULTY_MATH_ABSTRACT_HIGHER_WORDS,
    DIFFICULTY_MATH_BOOLEAN_FEATURE_HINTS,
    DIFFICULTY_MATH_CALC_STEP_MARKERS,
    DIFFICULTY_MATH_KNOWLEDGE_HINTS,
    DIFFICULTY_MATH_TYPE_ALIASES,
    DIFFICULTY_SUBJECT_ALIASES,
    DIFFICULTY_UNCERTAINTY_WORDS,
)
from utils.exceptions import DifficultyException


SENTENCE_PATTERN = re.compile(r"[。！？?!]")


def normalize_subject(subject: Optional[str], default_subject: str = "data_structure") -> str:
    """把外部传入的学科名统一成模型目录使用的学科标识。"""
    if not subject:
        return default_subject

    normalized = DIFFICULTY_SUBJECT_ALIASES.get(str(subject).strip())
    if normalized:
        return normalized

    raise DifficultyException(f"暂不支持学科：{subject}")


def normalize_type(raw_type: Optional[object], subject: str) -> Optional[str]:
    """把不同来源的题型写法统一成训练时使用的类别。"""
    if raw_type is None:
        return None

    type_value = str(raw_type).strip()
    # 题型别名按学科拆开维护，避免不同学科把同一个原始题型映射到不同训练类别时互相污染。
    alias_mapping = (
        DIFFICULTY_DATA_STRUCTURE_TYPE_ALIASES
        if subject == "data_structure"
        else DIFFICULTY_MATH_TYPE_ALIASES
    )
    return alias_mapping.get(type_value, type_value)


def _infer_blank_position(text: str):
    marker_positions = [text.find(marker) for marker in ["______", "____", "（）", "()"] if marker in text]
    valid_positions = [position for position in marker_positions if position >= 0]
    if not valid_positions:
        return None
    return min(valid_positions)


def _infer_statement_metrics(text: str) -> dict:
    first_sentence = next((segment.strip() for segment in SENTENCE_PATTERN.split(text) if segment.strip()), "")
    score = 0
    if any(word in text for word in DIFFICULTY_CERTAINTY_WORDS):
        score += 1
    if any(word in text for word in DIFFICULTY_UNCERTAINTY_WORDS):
        score -= 1
    return {
        "statement_length": len(first_sentence) if first_sentence else None,
        "statement_certainty": score if first_sentence else None,
    }


def _infer_expected_answer_type(item: dict) -> Optional[str]:
    question_text = item.get("question_text", "")
    normalized_type = item.get("type")

    if normalized_type == "fill":
        if item.get("has_math"):
            return "表达式"
        if re.search(r"\d", question_text):
            return "数值"
        return "术语"
    if normalized_type == "short_answer":
        return "short_answer"
    return None


def _infer_math_knowledge(text: str) -> list[str]:
    """根据题面关键词推断数学知识点，作为显式知识标签缺失时的补充。"""
    inferred = set()
    lowered_text = text.lower()
    for knowledge, hints in DIFFICULTY_MATH_KNOWLEDGE_HINTS.items():
        if any(hint.lower() in lowered_text for hint in hints):
            inferred.add(knowledge)
    return sorted(inferred)


def _apply_data_structure_blank_position(item: dict, full_text: str) -> None:
    """补齐数据结构填空位置特征。"""
    item["blank_position"] = item.get("blank_position")
    if item["blank_position"] is None:
        item["blank_position"] = _infer_blank_position(full_text)


def _apply_data_structure_statement_metrics(item: dict, full_text: str) -> None:
    """补齐数据结构题的陈述长度和确定性。"""
    statement_metrics = _infer_statement_metrics(full_text)
    if item.get("statement_length") is None:
        item["statement_length"] = statement_metrics["statement_length"]
    if item.get("statement_certainty") is None:
        item["statement_certainty"] = statement_metrics["statement_certainty"]


def _apply_data_structure_expected_answer_type(item: dict) -> None:
    """补齐数据结构题的预期答案类型。"""
    if item.get("expected_answer_type") is None:
        item["expected_answer_type"] = _infer_expected_answer_type(item)


def data_structure_handler(item: dict, full_text: str) -> None:
    """补齐数据结构学科训练阶段常见的结构化特征。"""
    _apply_data_structure_blank_position(item, full_text)
    _apply_data_structure_statement_metrics(item, full_text)
    _apply_data_structure_expected_answer_type(item)


def _apply_math_knowledge(item: dict, full_text: str) -> None:
    """合并题面推断出的数学知识点。"""
    provided_knowledge = item.get("knowledge") or []
    inferred_knowledge = _infer_math_knowledge(full_text)
    item["knowledge"] = sorted(set(provided_knowledge) | set(inferred_knowledge))


def _apply_math_boolean_features(item: dict, full_text: str) -> None:
    """补齐数学题中的布尔规则特征。"""
    lowered_text = full_text.lower()
    for feature_name, hints in DIFFICULTY_MATH_BOOLEAN_FEATURE_HINTS.items():
        value = item.get(feature_name)
        if value is None:
            item[feature_name] = any(hint.lower() in lowered_text for hint in hints)


def _apply_math_calc_steps(item: dict, full_text: str) -> None:
    """估算数学题的计算步骤复杂度。"""
    if item.get("calc_steps") is None:
        item["calc_steps"] = max(
            1,
            min(4, sum(full_text.count(marker) for marker in DIFFICULTY_MATH_CALC_STEP_MARKERS) // 2 + 1),
        )


def _apply_math_abstract_level(item: dict, full_text: str) -> None:
    """估算数学题的抽象层级。"""
    if item.get("abstract_level") is None:
        abstract_score = 1
        if any(word in full_text for word in DIFFICULTY_MATH_ABSTRACT_CORE_WORDS):
            abstract_score += 1
        if any(word in full_text for word in DIFFICULTY_MATH_ABSTRACT_HIGHER_WORDS):
            abstract_score += 1
        item["abstract_level"] = min(4, abstract_score)


def math_handler(item: dict, full_text: str) -> None:
    """补齐数学学科训练阶段使用的结构化特征。"""
    # 数学题的规则特征比数据结构更密，拆成几个小步骤后更方便单独调整某类规则。
    _apply_math_knowledge(item, full_text)
    _apply_math_boolean_features(item, full_text)
    _apply_math_calc_steps(item, full_text)
    _apply_math_abstract_level(item, full_text)


SUBJECT_HANDLER_REGISTRY: dict[str, Callable[[dict, str], None]] = {
    "data_structure": data_structure_handler,
    "math": math_handler,
}
