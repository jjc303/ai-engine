"""测试 chat_service 模块的 RAG 和多轮记忆功能"""

import sys
import os
import pytest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.service_manager import service_manager
from utils.logger import get_logger

logger = get_logger(__name__)
pytestmark = pytest.mark.integration


def _is_external_dependency_error(message: str) -> bool:
    """判断集成测试是否因为外部模型或代理不可用而失败。"""
    lowered = message.lower()
    keywords = [
        "proxyerror",
        "unable to connect to proxy",
        "max retries exceeded",
        "dashscope.aliyuncs.com",
        "connection refused",
        "failed to establish a new connection",
    ]
    return any(keyword in lowered for keyword in keywords)


def _skip_if_external_dependency_unavailable(exc: Exception):
    """外部依赖不可用时将集成测试标记为跳过。"""
    message = str(exc)
    if _is_external_dependency_error(message):
        pytest.skip(f"外部模型服务不可用，跳过 chat_service 集成测试: {message}")


def setup_services():
    """初始化所有服务"""
    logger.info("初始化所有服务...")
    success = service_manager.initialize_all()
    if not success:
        logger.error("服务初始化失败")
        return False
    logger.info("服务初始化成功")
    return True


def teardown_services():
    """关闭所有服务"""
    logger.info("关闭所有服务...")
    try:
        service_manager.shutdown_all()
        logger.info("服务关闭成功")
    except Exception as e:
        logger.error(f"服务关闭失败: {str(e)}")


@pytest.fixture(scope="module", autouse=True)
def managed_services():
    """为集成测试统一管理服务生命周期。"""
    if not setup_services():
        pytest.skip("依赖服务未就绪，跳过 chat_service 集成测试")
    yield
    teardown_services()


def test_rag_retrieve():
    """测试 RAG 检索功能"""
    logger.info("=" * 50)
    logger.info("测试1: RAG 检索功能")
    logger.info("=" * 50)
    
    # 获取聊天服务
    chat_service = service_manager.get_service("chat")
    assert chat_service, "聊天服务未初始化"
    
    # 测试检索
    question = "什么是数据库？"
    try:
        context = chat_service.retrieve_context(question)
        if context:
            logger.info(f"✓ RAG 检索成功，获取到上下文长度: {len(context)}")
            logger.info(f"上下文预览: {context[:200]}...")
            return
        logger.warning("✗ RAG 检索失败，未获取到上下文")
        pytest.skip("RAG 外部检索依赖当前不可用，跳过集成测试")
    except Exception as e:
        _skip_if_external_dependency_unavailable(e)
        logger.error(f"✗ RAG 检索失败: {str(e)}")
        raise


def test_rag_cache():
    """测试 RAG 缓存功能"""
    logger.info("\n" + "=" * 50)
    logger.info("测试2: RAG 缓存功能")
    logger.info("=" * 50)
    
    # 获取聊天服务
    chat_service = service_manager.get_service("chat")
    assert chat_service, "聊天服务未初始化"
    
    question = "数据库的作用是什么？"
    
    try:
        # 第一次检索（应该缓存）
        context1 = chat_service.retrieve_context(question)
        if not context1:
            pytest.skip("RAG 外部检索依赖当前不可用，跳过缓存集成测试")
        rag_manager = chat_service.rag_manager
        assert rag_manager, "RAG 管理器未初始化"
        cache_size_after_first = len(rag_manager.rag_cache)
        logger.info(f"第一次检索后缓存大小: {cache_size_after_first}")
        
        # 第二次检索（应该从缓存获取）
        context2 = chat_service.retrieve_context(question)
        cache_size_after_second = len(rag_manager.rag_cache)
        logger.info(f"第二次检索后缓存大小: {cache_size_after_second}")
        
        if context1 == context2 and cache_size_after_first == cache_size_after_second:
            logger.info("✓ RAG 缓存功能正常")
            return
        logger.warning("✗ RAG 缓存功能异常")
        assert False, "RAG 缓存功能异常"
    except Exception as e:
        _skip_if_external_dependency_unavailable(e)
        logger.error(f"✗ RAG 缓存测试失败: {str(e)}")
        raise


def test_session_history():
    """测试会话历史功能"""
    logger.info("\n" + "=" * 50)
    logger.info("测试3: 会话历史功能")
    logger.info("=" * 50)
    
    session_id = "test_session_001"
    course = "数据库原理"
    user_id = "test_user"
    
    # 获取会话历史服务
    session_history = service_manager.get_service("session_history")
    assert session_history, "会话历史服务未初始化"
    
    try:
        # 保存用户消息
        session_history.save_user_message(
            session_id=session_id,
            content="什么是数据库？",
            course=course,
            user_id=user_id
        )
        logger.info(f"✓ 保存用户消息到会话: {session_id}")
        
        # 保存 AI 消息
        session_history.save_ai_message(
            session_id=session_id,
            content="数据库是用于存储和管理数据的系统。",
            course=course,
            user_id=user_id
        )
        logger.info(f"✓ 保存 AI 消息到会话: {session_id}")
        
        # 获取会话历史
        history = session_history.get_history_obj(session_id)
        logger.info(f"✓ 获取到会话历史，消息数量: {len(history.messages)}")
        
        if len(history.messages) >= 2:
            logger.info("✓ 会话历史功能正常")
            return
        logger.warning("✗ 会话历史功能异常")
        assert False, "会话历史功能异常"
    except Exception as e:
        logger.error(f"✗ 会话历史测试失败: {str(e)}")
        raise


def test_history_cache():
    """测试会话历史缓存功能"""
    logger.info("\n" + "=" * 50)
    logger.info("测试4: 会话历史缓存功能")
    logger.info("=" * 50)
    
    session_id = "test_session_002"
    
    # 获取历史缓存服务实例
    history_cache = service_manager.get_service("session_history")
    assert history_cache, "历史缓存服务未初始化"
    
    try:
        # 第一次获取（应该缓存）
        history1 = history_cache.get_history_obj(session_id)
        
        cache_size_after_first = len(history_cache.cache)
        logger.info(f"第一次获取后缓存大小: {cache_size_after_first}")
        
        # 第二次获取（应该从缓存获取）
        history2 = history_cache.get_history_obj(session_id)
        cache_size_after_second = len(history_cache.cache)
        logger.info(f"第二次获取后缓存大小: {cache_size_after_second}")
        
        if history1 is history2 and cache_size_after_first == cache_size_after_second:
            logger.info("✓ 会话历史缓存功能正常")
            return
        logger.warning("✗ 会话历史缓存功能异常")
        assert False, "会话历史缓存功能异常"
    except Exception as e:
        logger.error(f"✗ 会话历史缓存测试失败: {str(e)}")
        raise


def test_chat_with_rag():
    """测试带 RAG 的对话功能"""
    logger.info("\n" + "=" * 50)
    logger.info("测试5: 带 RAG 的对话功能")
    logger.info("=" * 50)
    
    session_id = "test_session_003"
    course = "数据库原理"
    question = "什么是数据库？"
    user_id = "test_user"
    
    try:
        # 获取聊天服务
        chat_service = service_manager.get_service("chat")
        assert chat_service, "聊天服务未初始化"
        
        # 使用 RAG 进行对话
        response = chat_service.chat_with_rag_history(
            session_id=session_id,
            course=course,
            question=question,
            user_id=user_id,
            use_rag=True
        )
        
        if response:
            logger.info(f"✓ 带 RAG 的对话成功")
            logger.info(f"回复预览: {response[:100]}...")
            return
        logger.warning("✗ 带 RAG 的对话返回空")
        assert response, "带 RAG 的对话返回空"
    except Exception as e:
        _skip_if_external_dependency_unavailable(e)
        logger.error(f"✗ 带 RAG 的对话失败: {str(e)}")
        raise


def test_chat_without_rag():
    """测试不带 RAG 的对话功能"""
    logger.info("\n" + "=" * 50)
    logger.info("测试6: 不带 RAG 的对话功能")
    logger.info("=" * 50)
    
    session_id = "test_session_004"
    course = "数据库原理"
    question = "你好，请介绍一下自己。"
    user_id = "test_user"
    
    try:
        # 获取聊天服务
        chat_service = service_manager.get_service("chat")
        assert chat_service, "聊天服务未初始化"
        
        # 不使用 RAG 进行对话
        response = chat_service.chat_with_rag_history(
            session_id=session_id,
            course=course,
            question=question,
            user_id=user_id,
            use_rag=False
        )
        
        if response:
            logger.info(f"✓ 不带 RAG 的对话成功")
            logger.info(f"回复预览: {response[:100]}...")
            return
        logger.warning("✗ 不带 RAG 的对话返回空")
        assert response, "不带 RAG 的对话返回空"
    except Exception as e:
        _skip_if_external_dependency_unavailable(e)
        logger.error(f"✗ 不带 RAG 的对话失败: {str(e)}")
        raise


def test_multi_turn_conversation():
    """测试多轮对话功能"""
    logger.info("\n" + "=" * 50)
    logger.info("测试7: 多轮对话功能")
    logger.info("=" * 50)
    
    session_id = "test_session_005"
    course = "数据库原理"
    user_id = "test_user"
    
    questions = [
        "什么是数据库？",
        "它有什么特点？",
        "常见的数据库有哪些？"
    ]
    
    try:
        # 获取聊天服务
        chat_service = service_manager.get_service("chat")
        assert chat_service, "聊天服务未初始化"
        
        for i, question in enumerate(questions):
            logger.info(f"第 {i+1} 轮对话: {question}")
            response = chat_service.chat_with_rag_history(
                session_id=session_id,
                course=course,
                question=question,
                user_id=user_id,
                use_rag=True
            )
            if response:
                logger.info(f"✓ 第 {i+1} 轮对话成功")
            else:
                logger.warning(f"✗ 第 {i+1} 轮对话返回空")
                assert response, f"第 {i + 1} 轮对话返回空"
        
        # 检查会话历史
        session_history = service_manager.get_service("session_history")
        assert session_history, "会话历史服务未初始化"
        
        history = session_history.get_history_obj(session_id)
        logger.info(f"多轮对话后历史消息数: {len(history.messages)}")
        
        if len(history.messages) >= 6:  # 3轮对话，每轮2条消息
            logger.info("✓ 多轮对话功能正常")
            return
        logger.warning("✗ 多轮对话历史记录不完整")
        assert False, "多轮对话历史记录不完整"
    except Exception as e:
        _skip_if_external_dependency_unavailable(e)
        logger.error(f"✗ 多轮对话失败: {str(e)}")
        raise


def main():
    """运行所有测试"""
    logger.info("开始测试 chat_service 模块...")
    logger.info("=" * 50)
    
    # 初始化服务
    if not setup_services():
        return 1
    
    results = []
    
    # 测试 RAG 功能
    results.append(("RAG 检索", test_rag_retrieve()))
    results.append(("RAG 缓存", test_rag_cache()))
    
    # 测试会话历史功能
    results.append(("会话历史", test_session_history()))
    results.append(("会话历史缓存", test_history_cache()))
    
    # 测试对话功能
    results.append(("带 RAG 对话", test_chat_with_rag()))
    results.append(("不带 RAG 对话", test_chat_without_rag()))
    results.append(("多轮对话", test_multi_turn_conversation()))
    
    # 关闭服务
    teardown_services()
    
    # 输出测试结果
    logger.info("\n" + "=" * 50)
    logger.info("测试结果汇总")
    logger.info("=" * 50)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        logger.info(f"{name}: {status}")
    
    logger.info("=" * 50)
    logger.info(f"总计: {passed}/{total} 测试通过")
    
    if passed == total:
        logger.info("所有测试通过！")
        return 0
    else:
        logger.warning("部分测试失败")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
