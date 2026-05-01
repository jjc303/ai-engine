"""Difficulty ranking service."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Optional

import numpy as np

from config.config import settings
from services.base import BaseService
from services.embedding_service import EmbeddingService
from utils.exceptions import DifficultyException
from .feature_extractor import DifficultyFeatureExtractor
from .model_store import DifficultyModelStore
from .subject_handlers import normalize_subject


class DifficultyRanker(BaseService):
    """difficulty external service entry."""

    def __init__(self):
        super().__init__()
        self._model_lock = threading.RLock()
        self._default_subject = "data_structure"
        self._model_store = DifficultyModelStore(settings.DIFFICULTY_MODEL_DIR, logger=self.logger)
        self._feature_extractor = DifficultyFeatureExtractor()
        self._subject_models = self._model_store.subject_models
        self._embedding_service: Optional[EmbeddingService] = None
        self._result_cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._max_result_cache_size = 256
        self._result_cache_ttl_seconds = 300
        self._zero_embedding = np.zeros(settings.EMBEDDING_DIMENSION, dtype=np.float32)

    def initialize(self) -> bool:
        with self._model_lock:
            if self._subject_models and self._embedding_service:
                return True

            try:
                from services.service_manager import service_manager

                self._embedding_service = service_manager.get_service("embedding", require_initialized=True)
                if not self._embedding_service:
                    self._log_error("初始化难度评级模型失败：Embedding 服务不可用")
                    return False

                self._ensure_subject_model_loaded(self._default_subject)
                return True
            except Exception as error:
                self._log_error("初始化难度评级模型失败", error)
                return False

    def health_check(self) -> dict:
        try:
            loaded_subjects = self._model_store.get_loaded_subjects()
            if not loaded_subjects:
                return {"status": "error", "message": "未加载任何难度模型"}
            if not self._embedding_service:
                return {"status": "error", "message": "Embedding 服务未初始化"}

            return {
                "status": "ok",
                "message": "难度评级服务运行正常",
                "loaded_subjects": loaded_subjects,
                "default_subject": self._default_subject,
            }
        except Exception as error:
            return {"status": "error", "message": str(error)}

    def shutdown(self):
        try:
            self._log_info("关闭难度评级服务...")
            self._model_store.clear()
            self._embedding_service = None
            self._result_cache.clear()
            self._log_info("难度评级服务关闭成功")
        except Exception as error:
            self._log_error("关闭难度评级服务失败", error)

    def _build_result_cache_key(self, question: dict, subject: str) -> str:
        return f"{subject}:{json.dumps(question, ensure_ascii=False, sort_keys=True, default=str)}"

    def _get_cached_result(self, cache_key: str):
        with self._cache_lock:
            cached_item = self._result_cache.get(cache_key)
            if cached_item is None:
                return None

            cached_at, cached_result = cached_item
            if time.time() - cached_at > self._result_cache_ttl_seconds:
                self._result_cache.pop(cache_key, None)
                return None

            self._result_cache.move_to_end(cache_key)
            copied = dict(cached_result)
            copied["cache_hit"] = True
            return copied

    def _cache_result(self, cache_key: str, result: dict) -> None:
        with self._cache_lock:
            self._result_cache[cache_key] = (time.time(), dict(result))
            self._result_cache.move_to_end(cache_key)
            while len(self._result_cache) > self._max_result_cache_size:
                self._result_cache.popitem(last=False)

    def _normalize_subject(self, subject: Optional[str]) -> str:
        return normalize_subject(subject, self._default_subject)

    def _ensure_subject_model_loaded(self, subject: str) -> None:
        self._model_store.ensure_subject_loaded(subject)

    def _build_full_text(self, item: dict) -> str:
        return self._feature_extractor._build_full_text(item)

    def _extract_text_features(self, text: str) -> dict:
        return self._feature_extractor._extract_text_features(text)

    def _extract_option_features(self, options) -> dict:
        return self._feature_extractor._extract_option_features(options)

    def _process_question(self, question: dict, subject: str) -> dict:
        resources = self._model_store.get_subject_resources(subject)
        return self._feature_extractor.extract(question, subject, resources["encoding_mappings"])

    def _extract_features_for_prediction(
        self,
        item: dict,
        embedding: np.ndarray,
        subject: str,
    ) -> tuple[np.ndarray, list[str]]:
        fallback_reasons: list[str] = []

        if embedding is None or (hasattr(embedding, "__len__") and len(embedding) == 0):
            embedding = self._zero_embedding
            fallback_reasons.append("zero_embedding")

        if not isinstance(embedding, np.ndarray):
            embedding = np.array(embedding, dtype=np.float32)

        resources = self._model_store.get_subject_resources(subject)
        feature_plan = resources["feature_plan"]
        features = []

        for feature_type, feature_value in feature_plan:
            if feature_type == "vector":
                index = feature_value
                if index < len(embedding):
                    features.append(float(embedding[index]))
                else:
                    features.append(np.nan)
                    fallback_reasons.append(f"invalid_vector_index:{index}")
            elif feature_type == "invalid_vector":
                features.append(np.nan)
                fallback_reasons.append("invalid_vector")
            else:
                key = feature_value
                value = item.get(key, None)
                if value is None:
                    features.append(np.nan)
                    fallback_reasons.append(f"missing_feature:{key}")
                else:
                    try:
                        features.append(float(value))
                    except (ValueError, TypeError) as error:
                        self._log_warning(
                            f"特征 '{key}' 转换失败: 值 '{value}' (类型: {type(value).__name__})，将使用 NaN。错误: {str(error)}"
                        )
                        features.append(np.nan)
                        fallback_reasons.append(f"invalid_feature:{key}")

        return np.array(features, dtype=np.float32), fallback_reasons

    async def _aget_embeddings(self, texts: list[str]) -> np.ndarray:
        if not self._embedding_service:
            raise DifficultyException("Embedding 服务未初始化")
        embeddings = await self._embedding_service.aembed_documents(texts, text_type="document")
        if not embeddings:
            return np.array([], dtype=np.float32)
        return np.array(embeddings, dtype=np.float32)

    def _subject_source(self, original_subject: Optional[str], normalized_subject: str) -> str:
        if not original_subject:
            return "default"
        if str(original_subject).strip() == normalized_subject:
            return "input"
        return "normalized"

    async def arank_difficulty(self, questions: list) -> list:
        if not isinstance(questions, list):
            raise DifficultyException(f"输入必须是列表类型，实际类型: {type(questions)}")
        if not questions:
            return []

        for index, question in enumerate(questions):
            if not isinstance(question, dict):
                raise DifficultyException(f"第 {index + 1} 个题目必须是字典类型，实际类型: {type(question)}")
            if "question_text" not in question:
                raise DifficultyException(f"第 {index + 1} 个题目缺少必需的 'question_text' 字段")
            if not question["question_text"] or not isinstance(question["question_text"], str):
                raise DifficultyException(f"第 {index + 1} 个题目的 'question_text' 必须是非空字符串")

        with self._model_lock:
            if (not self._subject_models or not self._embedding_service) and not self.initialize():
                raise DifficultyException("难度评级模型初始化失败")

        pending_indices = []
        pending_texts = []
        cached_results = {}
        question_subjects: dict[int, str] = {}
        question_subject_sources: dict[int, str] = {}

        for index, question in enumerate(questions):
            original_subject = question.get("subject")
            subject = self._normalize_subject(original_subject)
            subject_source = self._subject_source(original_subject, subject)
            question_subjects[index] = subject
            question_subject_sources[index] = subject_source

            cache_key = self._build_result_cache_key(question, subject)
            cached_result = self._get_cached_result(cache_key)
            if cached_result is not None:
                cached_results[index] = cached_result
            else:
                pending_indices.append(index)
                pending_texts.append(question["question_text"])

        pending_embedding_map: dict[int, np.ndarray] = {}
        embedding_fetch_failed = False
        embedding_fetch_error: Optional[str] = None

        if pending_texts:
            try:
                pending_embeddings = await self._aget_embeddings(pending_texts)
                if len(pending_embeddings) == 0:
                    embedding_fetch_failed = True
                    embedding_fetch_error = "embedding_empty"
                else:
                    for offset, question_index in enumerate(pending_indices):
                        if offset < len(pending_embeddings):
                            pending_embedding_map[question_index] = pending_embeddings[offset]
                        else:
                            pending_embedding_map[question_index] = self._zero_embedding
            except Exception as error:
                embedding_fetch_failed = True
                embedding_fetch_error = str(error)
                self._log_error("批量获取 embedding 失败，将使用零向量兜底", error)

        results = []
        for index, question in enumerate(questions):
            try:
                if index in cached_results:
                    results.append(cached_results[index])
                    continue

                subject = question_subjects[index]
                subject_source = question_subject_sources[index]
                cache_key = self._build_result_cache_key(question, subject)

                fallback_reasons: list[str] = []
                fallback_used = False

                if subject_source != "input":
                    fallback_used = True
                    fallback_reasons.append("default_subject" if subject_source == "default" else "normalized_subject")

                with self._model_lock:
                    resources = self._model_store.ensure_subject_loaded(subject)

                processed_question = self._feature_extractor.extract(
                    question,
                    subject,
                    resources["encoding_mappings"],
                )

                if embedding_fetch_failed:
                    embedding = self._zero_embedding
                    fallback_used = True
                    fallback_reasons.append(f"embedding_error:{embedding_fetch_error or 'unknown'}")
                    embedding_status = "fallback_zero"
                else:
                    embedding = pending_embedding_map.get(index)
                    if embedding is None or len(embedding) == 0:
                        embedding = self._zero_embedding
                        fallback_used = True
                        fallback_reasons.append("zero_embedding")
                        embedding_status = "fallback_zero"
                    else:
                        embedding_status = "ok"

                features, feature_fallbacks = self._extract_features_for_prediction(
                    processed_question,
                    embedding,
                    subject,
                )
                if feature_fallbacks:
                    fallback_used = True
                    fallback_reasons.extend(feature_fallbacks)

                prediction = resources["model"].predict(features.reshape(1, -1))[0]
                difficulty_level = int(prediction) + 1

                result = {
                    "success": True,
                    "subject": subject,
                    "difficulty": float(prediction),
                    "level": difficulty_level,
                    "error": None,
                    "cache_hit": False,
                    "fallback_used": fallback_used,
                    "fallback_reasons": sorted(set(fallback_reasons)),
                    "embedding_status": embedding_status,
                    "subject_source": subject_source,
                }
                self._cache_result(cache_key, result)
                results.append(result)
            except Exception as error:
                self._log_error(f"第 {index + 1} 个题目难度评级失败", error)
                results.append(
                    {
                        "success": False,
                        "subject": question_subjects.get(index),
                        "difficulty": None,
                        "level": None,
                        "error": str(error),
                        "cache_hit": False,
                        "fallback_used": False,
                        "fallback_reasons": [],
                        "embedding_status": "failed",
                        "subject_source": question_subject_sources.get(index),
                    }
                )

        return results