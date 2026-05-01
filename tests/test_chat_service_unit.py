"""chat_service 单元测试。"""

import asyncio
from unittest.mock import Mock

import pytest

from services.chat_service import ChatService


pytestmark = pytest.mark.unit


def test_chat_with_rag_history_reuses_shared_persist_path(monkeypatch):
    """同步入口应复用 session_history 的统一完整落库方法。"""
    service = ChatService()
    service.chain_with_history = Mock()
    service.chain_with_history.invoke.return_value = Mock(content="测试回答")
    service.session_history = Mock()

    persisted_rounds = []

    def fake_persist(session_id, question, answer, course, user_id=None):
        persisted_rounds.append((session_id, question, answer, course, user_id))

    service.session_history.save_chat_round = fake_persist
    monkeypatch.setattr(service, "retrieve_context", lambda question: "相关知识")

    answer = service.chat_with_rag_history(
        session_id="session-1",
        course="数据库",
        question="什么是事务？",
        user_id="user-1",
        use_rag=True,
    )

    assert answer == "测试回答"
    assert persisted_rounds == [
        ("session-1", "什么是事务？", "测试回答", "数据库", "user-1")
    ]


def test_chat_with_rag_history_without_rag_uses_empty_context(monkeypatch):
    """关闭 RAG 时应直接走空上下文，不触发检索。"""
    service = ChatService()
    service.chain_with_history = Mock()
    service.chain_with_history.invoke.return_value = Mock(content="普通回答")
    service.session_history = Mock()
    service.session_history.save_chat_round = Mock()

    def fail_retrieve(_question):
        raise AssertionError("关闭 RAG 时不应调用检索")

    monkeypatch.setattr(service, "retrieve_context", fail_retrieve)

    answer = service.chat_with_rag_history(
        session_id="session-2",
        course="数据库",
        question="你好",
        user_id="user-2",
        use_rag=False,
    )

    assert answer == "普通回答"
    service.chain_with_history.invoke.assert_called_once_with(
        {"course": "数据库", "question": "你好", "context": ""},
        config={"configurable": {"session_id": "session-2"}},
    )


def test_achat_with_rag_history_reuses_async_persist_path(monkeypatch):
    """异步入口应复用 session_history 的统一异步完整落库方法。"""
    service = ChatService()
    service.session_history = Mock()
    persisted_rounds = []

    async def fake_build_context(question, use_rag):
        assert question == "什么是索引？"
        assert use_rag is True
        return "异步上下文"

    async def fake_invoke(session_id, course, question, context):
        assert (session_id, course, question, context) == (
            "session-3",
            "数据库",
            "什么是索引？",
            "异步上下文",
        )
        return Mock(content="异步回答")

    async def fake_save(session_id, question, answer, course, user_id=None):
        persisted_rounds.append((session_id, question, answer, course, user_id))

    monkeypatch.setattr(service, "_abuild_context", fake_build_context)
    monkeypatch.setattr(service, "_ainvoke_chain_with_history", fake_invoke)
    service.session_history.asave_chat_round = fake_save

    answer = asyncio.run(
        service.achat_with_rag_history(
            session_id="session-3",
            course="数据库",
            question="什么是索引？",
            user_id="user-3",
            use_rag=True,
        )
    )

    assert answer == "异步回答"
    assert persisted_rounds == [
        ("session-3", "什么是索引？", "异步回答", "数据库", "user-3")
    ]
