#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""difficulty 服务测试。"""

import asyncio
import os
import sys

import numpy as np
import pytest
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config/app.env"))

from services.difficulty_service import DifficultyRanker


class FakeEmbeddingService:
    def __init__(self, dimension: int = 1024):
        self.dimension = dimension
        self.call_count = 0

    async def aembed_documents(self, texts, text_type="document"):
        self.call_count += 1
        vector = np.zeros(self.dimension, dtype=np.float32).tolist()
        return [vector for _ in texts]


def _install_fake_embedding_service(ranker: DifficultyRanker, monkeypatch, fake_service: FakeEmbeddingService):
    ranker._embedding_service = fake_service

    class FakeServiceManager:
        @staticmethod
        def get_service(name, require_initialized=False):
            if name == "embedding":
                return fake_service
            return None

    monkeypatch.setattr("services.service_manager.service_manager", FakeServiceManager())


def test_difficulty_ranking(monkeypatch):
    """测试 difficulty 主链路。"""
    ranker = DifficultyRanker()
    fake_embedding_service = FakeEmbeddingService()
    _install_fake_embedding_service(ranker, monkeypatch, fake_embedding_service)

    async def run_async_checks(test_questions):
        for question in test_questions:
            result = await ranker.arank_difficulty([question])
            assert result, "未返回评级结果"
            assert result[0]["success"], f"评级失败: {result[0].get('error', '未知错误')}"

        processed = ranker._process_question(test_questions[0].copy(), "math")
        embeddings = await ranker._aget_embeddings([test_questions[0]["question_text"]])
        embedding = embeddings[0] if len(embeddings) > 0 else np.zeros(1024, dtype=np.float32)
        return processed, embedding

    try:
        assert ranker.initialize(), "初始化失败"

        test_questions = [
            {"question_text": "1+1等于几？", "type": "choice", "subject": "数学", "knowledge": ["basic"]},
            {
                "question_text": "以下哪种数据结构是线性的？",
                "options": ["A. 栈", "B. 图", "C. 队列", "D. 二叉树"],
                "answer": "C",
                "type": "single",
                "subject": "数据结构",
            },
            {
                "question_text": "请简述快速排序的时间复杂度分析",
                "options": [],
                "answer": "快速排序的平均时间复杂度是 O(nlogn)，最坏情况是 O(n^2)，最好情况是 O(nlogn)。",
                "type": "essay",
                "subject": "数据结构",
            },
        ]
        processed, embedding = asyncio.run(run_async_checks(test_questions))

        features = ranker._extract_features_for_prediction(processed.copy(), embedding, "math")
        assert len(features) > 0, "特征提取结果为空"

        health_status = ranker.health_check()
        assert health_status["status"] == "ok"
    finally:
        ranker.shutdown()


def test_subject_specific_feature_extraction(monkeypatch):
    """测试不同学科的专属特征提取。"""
    ranker = DifficultyRanker()
    _install_fake_embedding_service(ranker, monkeypatch, FakeEmbeddingService())
    try:
        assert ranker.initialize(), "初始化失败"
        ranker._ensure_subject_model_loaded("math")

        math_question = {
            "question_text": "利用洛必达法则计算极限，并讨论参数 a 对结果的影响。",
            "type": "选择题",
            "subject": "数学",
        }
        processed_math = ranker._process_question(math_question, "math")
        assert processed_math["type_onehot_0"] == 1
        assert processed_math["requires_lhospital"] is True
        assert processed_math["has_parameter"] is True
        assert processed_math["knowledge_count"] >= 1

        ds_question = {
            "question_text": "若在线性表中进行查找，结果填入______。",
            "type": "填空题",
            "subject": "数据结构",
            "topic": "查找",
        }
        processed_ds = ranker._process_question(ds_question, "data_structure")
        assert processed_ds["topic_freq"] >= 0
        expected_type_flags = [value for key, value in processed_ds.items() if key.startswith("expected_answer_type_onehot_")]
        assert sum(expected_type_flags) == 1
        assert processed_ds["blank_position"] is not None
    finally:
        ranker.shutdown()


@pytest.mark.unit
def test_extract_features_for_prediction_uses_precomputed_feature_plan(monkeypatch):
    """预解析 feature_plan 后，特征顺序仍应和训练期保持一致。"""
    ranker = DifficultyRanker()
    _install_fake_embedding_service(ranker, monkeypatch, FakeEmbeddingService())
    try:
        assert ranker.initialize(), "初始化失败"
        ranker._ensure_subject_model_loaded("math")

        resources = ranker._model_store.get_subject_resources("math")
        assert "feature_plan" in resources
        assert resources["feature_plan"]

        item = ranker._process_question(
            {"question_text": "利用洛必达法则求极限。", "type": "选择题", "subject": "数学"},
            "math",
        )
        features = ranker._extract_features_for_prediction(item, np.zeros(1024, dtype=np.float32), "math")
        assert len(features) == len(resources["feature_keys"])
    finally:
        ranker.shutdown()


@pytest.mark.unit
def test_arank_difficulty_uses_short_result_cache(monkeypatch):
    """同题短时间重复请求应命中结果缓存，避免重复调用 embedding。"""
    ranker = DifficultyRanker()
    fake_embedding_service = FakeEmbeddingService()
    _install_fake_embedding_service(ranker, monkeypatch, fake_embedding_service)

    try:
        assert ranker.initialize(), "初始化失败"

        question = {
            "question_text": "利用洛必达法则计算极限。",
            "type": "选择题",
            "subject": "数学",
        }

        first_result = asyncio.run(ranker.arank_difficulty([question]))
        second_result = asyncio.run(ranker.arank_difficulty([question]))

        assert first_result == second_result
        assert fake_embedding_service.call_count == 1
    finally:
        ranker.shutdown()
