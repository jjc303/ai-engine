"""difficulty 特征提取与编码。"""

from __future__ import annotations

import re

import numpy as np

from models.difficulty.feature_config import (
    DIFFICULTY_ACTION_VERBS,
    DIFFICULTY_CALC_WORDS,
    DIFFICULTY_CODE_PATTERNS,
    DIFFICULTY_COMPARE_WORDS,
    DIFFICULTY_CONDITION_WORDS,
    DIFFICULTY_KEYWORDS,
    DIFFICULTY_MATH_PATTERNS,
    DIFFICULTY_MULTI_STEP_WORDS,
    DIFFICULTY_NEGATIVE_WORDS,
    DIFFICULTY_QUESTION_WORDS,
    DIFFICULTY_TECHNICAL_TERMS,
)
from .subject_handlers import SUBJECT_HANDLER_REGISTRY, normalize_type


WORD_PATTERN = re.compile(r"[\w]+")
SENTENCE_PATTERN = re.compile(r"[。！？?!]")
CODE_PATTERNS = [re.compile(pattern) for pattern in DIFFICULTY_CODE_PATTERNS]
MATH_PATTERNS = [re.compile(pattern) for pattern in DIFFICULTY_MATH_PATTERNS]
MISSING_FEATURES = ["blank_position", "expected_answer_type", "statement_length", "statement_certainty"]


class DifficultyFeatureExtractor:
    """负责 difficulty 的通用特征、学科特征和编码处理。"""

    def __init__(self):
        self._technical_terms = DIFFICULTY_TECHNICAL_TERMS
        self._action_verbs = DIFFICULTY_ACTION_VERBS
        self._negative_words = DIFFICULTY_NEGATIVE_WORDS
        self._question_words = DIFFICULTY_QUESTION_WORDS
        self._compare_words = DIFFICULTY_COMPARE_WORDS
        self._condition_words = DIFFICULTY_CONDITION_WORDS
        self._calc_words = DIFFICULTY_CALC_WORDS
        self._multi_step_words = DIFFICULTY_MULTI_STEP_WORDS
        self._keywords = DIFFICULTY_KEYWORDS

    @staticmethod
    def _count_contains(text: str, candidates) -> int:
        """统计文本中命中的关键词数量。"""
        return sum(1 for candidate in candidates if candidate in text)

    @staticmethod
    def _has_any_contains(text: str, candidates) -> bool:
        """判断文本是否命中任意一个关键词。"""
        return any(candidate in text for candidate in candidates)

    def _build_full_text(self, item: dict) -> str:
        """把题干、选项、答案拼成统一文本，保持训练期和预测期的文本视角一致。"""
        text = item.get("question_text", "")

        if "options" in item and item["options"]:
            options_str = " 选项："
            if isinstance(item["options"], list):
                for option in item["options"]:
                    options_str += f"{option} "
            else:
                for key, value in item["options"].items():
                    options_str += f"{key}：{value} "
            text += options_str

        if "answer" in item and item["answer"]:
            text += f" 答案：{item['answer']}"

        return text

    def _extract_text_features(self, text: str) -> dict:
        features = {}
        features["char_count"] = len(text)

        words = WORD_PATTERN.findall(text)
        word_count = len(words)
        features["word_count"] = word_count

        sentences = SENTENCE_PATTERN.split(text)
        features["sentence_count"] = len([segment for segment in sentences if segment.strip()])
        features["avg_word_length"] = sum(len(word) for word in words) / word_count if word_count > 0 else 0
        features["digit_count"] = sum(1 for char in text if char.isdigit())

        # 关键词匹配统一走轻量辅助方法，避免把相同的 contains 逻辑散落在函数里。
        term_count = self._count_contains(text, self._technical_terms)
        action_verb_count = self._count_contains(text, self._action_verbs)
        keyword_count = self._count_contains(text, self._keywords)

        has_negative = self._has_any_contains(text, self._negative_words)
        has_question_word = self._has_any_contains(text, self._question_words)
        has_compare_word = self._has_any_contains(text, self._compare_words)
        has_condition_word = self._has_any_contains(text, self._condition_words)
        requires_calculation = self._has_any_contains(text, self._calc_words)
        requires_multiple_steps = self._has_any_contains(text, self._multi_step_words)

        features["term_density"] = term_count / word_count if word_count > 0 else 0
        features["action_verb_count"] = action_verb_count
        features["has_negative"] = 1 if has_negative else 0
        features["has_question_word"] = 1 if has_question_word else 0
        features["has_compare_word"] = 1 if has_compare_word else 0
        features["has_condition_word"] = 1 if has_condition_word else 0
        features["requires_calculation"] = 1 if requires_calculation else 0
        features["requires_multiple_steps"] = 1 if requires_multiple_steps else 0
        features["keyword_count"] = keyword_count
        features["has_code"] = 1 if any(pattern.search(text) for pattern in CODE_PATTERNS) else 0
        features["has_math"] = 1 if any(pattern.search(text) for pattern in MATH_PATTERNS) else 0
        return features

    def _extract_option_features(self, options) -> dict:
        features = {}
        if options:
            option_values = list(options.values()) if isinstance(options, dict) else list(options)
            features["num_options"] = len(option_values)
            option_lengths = [len(str(option)) for option in option_values]
            features["option_length_std"] = float(np.std(option_lengths)) if len(option_lengths) > 1 else 0
            features["has_all_of_above"] = (
                1 if any("以上" in str(option) and "正确" in str(option) for option in option_values) else 0
            )
        else:
            features["num_options"] = 0
            features["option_length_std"] = 0
            features["has_all_of_above"] = 0
        return features

    def _prepare_item(self, question: dict, subject: str) -> dict:
        """完成基础归一化，产出后续流程共享的题目副本。"""
        item = question.copy()
        normalized_type = normalize_type(item.get("type"), subject)
        if normalized_type is not None:
            item["type"] = normalized_type

        item["question_text"] = self._build_full_text(item)
        return item

    def _apply_common_features(self, item: dict) -> None:
        """补齐所有学科共用的文本和选项特征。"""
        text_features = self._extract_text_features(item["question_text"])
        item.update(text_features)

        if "options" in item:
            option_features = self._extract_option_features(item["options"])
            item.update(option_features)

    def _apply_subject_features(self, item: dict, subject: str) -> None:
        """调用学科处理器补齐专属特征。"""
        subject_handler = SUBJECT_HANDLER_REGISTRY.get(subject)
        if subject_handler:
            subject_handler(item, item["question_text"])

    def _cleanup_source_fields(self, item: dict) -> None:
        """删除只在特征提取阶段临时使用的原始字段。"""
        for key in ["options", "answer"]:
            item.pop(key, None)

    def extract(self, question: dict, subject: str, encoding_mappings: dict) -> dict:
        """执行 difficulty 预测前的完整特征提取与编码流程。"""
        item = self._prepare_item(question, subject)
        self._apply_common_features(item)
        self._apply_subject_features(item, subject)
        self._cleanup_source_fields(item)
        self._apply_encoding(item, subject, encoding_mappings)
        self._add_missing_features(item)
        return item

    def _apply_encoding(self, item: dict, subject: str, encoding_mappings: dict) -> None:
        # 题型 one-hot 是所有学科共享的第一层编码，后面再叠加学科专属编码。
        type_to_onehot = encoding_mappings.get("type_to_onehot", {})
        num_types = len(type_to_onehot)
        self._apply_onehot_encoding(item, "type", type_to_onehot, num_types, "type_onehot")

        if subject == "data_structure":
            self._apply_data_structure_encoding(item, encoding_mappings)
        elif subject == "math":
            self._apply_math_encoding(item, encoding_mappings)

    def _apply_data_structure_encoding(self, item: dict, encoding_mappings: dict) -> None:
        """应用数据结构学科独有的编码规则。"""
        expected_answer_type_to_onehot = encoding_mappings.get("expected_answer_type_to_onehot", {})
        train_topic_freq = encoding_mappings.get("train_topic_freq", {})
        num_expected_answer_types = len(expected_answer_type_to_onehot)

        # 训练阶段把 topic 做了频次编码，这里要按相同方式补齐，避免线上分布漂移。
        self._apply_frequency_encoding(item, "topic", train_topic_freq, "topic_freq")
        self._apply_onehot_encoding(
            item,
            "expected_answer_type",
            expected_answer_type_to_onehot,
            num_expected_answer_types,
            "expected_answer_type_onehot",
        )

    def _apply_math_encoding(self, item: dict, encoding_mappings: dict) -> None:
        """应用数学学科独有的编码规则。"""
        knowledge_to_onehot = encoding_mappings.get("knowledge_to_onehot", {})
        num_knowledge = len(knowledge_to_onehot)
        # 数学的 knowledge 是多标签特征，编码后不再保留原始列表字段。
        self._apply_multilabel_onehot_encoding(
            item,
            "knowledge",
            knowledge_to_onehot,
            num_knowledge,
            "knowledge_onehot",
        )
        item["knowledge_count"] = len(item.get("knowledge", []) or [])
        item.pop("knowledge", None)

    def _apply_multilabel_onehot_encoding(self, item: dict, field: str, mapping: dict, num_categories: int, prefix: str) -> None:
        values = item.get(field) or []
        onehot = [0] * num_categories
        for value in values:
            if value in mapping:
                onehot[mapping[value]] = 1
        for index, value in enumerate(onehot):
            item[f"{prefix}_{index}"] = value

    def _apply_onehot_encoding(self, item: dict, field: str, mapping: dict, num_categories: int, prefix: str) -> None:
        if field in item and item[field] is not None:
            value = item[field]
            onehot = [0] * num_categories
            if value in mapping:
                onehot[mapping[value]] = 1
            del item[field]
            for index, encoded in enumerate(onehot):
                item[f"{prefix}_{index}"] = encoded
        else:
            for index in range(num_categories):
                item[f"{prefix}_{index}"] = 0

    def _apply_frequency_encoding(self, item: dict, field: str, freq_mapping: dict, target_field: str) -> None:
        if field in item and item[field] is not None:
            value = item[field]
            item[target_field] = freq_mapping.get(value, 0)
            del item[field]
        else:
            item[target_field] = 0

    def _add_missing_features(self, item: dict) -> None:
        for feature in MISSING_FEATURES:
            if feature not in item:
                item[feature] = None
