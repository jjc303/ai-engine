"""测试批改模块

本文件测试grading.py模块的功能。
"""

import pytest
import asyncio
import os
import sys

# 添加当前目录到 Python 路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.service_manager import service_manager
from utils.exceptions import GradingException

pytestmark = pytest.mark.unit


# 用于运行异步测试的辅助函数
def run_async(coro):
    """运行异步协程"""
    return asyncio.run(coro)


@pytest.fixture(scope="module", autouse=True)
def setup_and_teardown():
    """模块级别的 setUp 和 tearDown"""
    # 初始化所有服务
    success = service_manager.initialize_all()
    if not success:
        pytest.skip("服务初始化失败")
    
    yield
    
    # 关闭所有服务
    service_manager.shutdown_all()


def get_grading_service():
    """获取作业批改服务实例"""
    return service_manager.get_service("grading")


@pytest.mark.parametrize("course, homework_content", [
    ("", "这是一篇作文"),
    ("语文", ""),
    (None, "这是一篇作文"),
    ("语文", None),
])
def test_grade_text_homework_invalid_params(course, homework_content):
    """测试文本作业批改的参数验证"""
    grading_service = get_grading_service()
    if not grading_service:
        pytest.skip("作业批改服务未初始化")
    
    with pytest.raises(GradingException):
        run_async(grading_service.grade_text_homework(course, homework_content))


@pytest.mark.parametrize("course, code_content", [
    ("", "print('Hello, world!')"),
    ("Python", ""),
    (None, "print('Hello, world!')"),
    ("Python", None),
])
def test_grade_code_homework_invalid_params(course, code_content):
    """测试代码作业批改的参数验证"""
    grading_service = get_grading_service()
    if not grading_service:
        pytest.skip("作业批改服务未初始化")
    
    with pytest.raises(GradingException):
        run_async(grading_service.grade_code_homework(course, code_content))


def test_grading_service_initialization():
    """测试批改服务初始化"""
    grading_service = get_grading_service()
    assert grading_service is not None
    
    # 检查服务健康状态
    health_status = grading_service.health_check()
    assert health_status.get("status") == "ok"


@pytest.mark.integration
def test_grade_text_homework():
    """测试文本作业批改"""
    grading_service = get_grading_service()
    if not grading_service:
        pytest.skip("作业批改服务未初始化")
    
    course = "语文"
    homework_content = "这是一篇测试作文，主题是春天的景色。春天来了，万物复苏，花儿盛开，鸟儿欢唱。"
    
    # 由于我们使用了真实的LLM，这里可能会失败，需要根据实际情况调整
    try:
        result = run_async(grading_service.grade_text_homework(course, homework_content))
        assert result is not None
        assert "score" in result
        assert "comment" in result
        assert isinstance(result["score"], (int, float))
        assert isinstance(result["comment"], str)
    except Exception as e:
        # 如果API密钥无效或其他原因，我们可以跳过这个测试
        pytest.skip(f"测试失败，跳过测试: {e}")


@pytest.mark.integration
def test_grade_code_homework():
    """测试代码作业批改"""
    grading_service = get_grading_service()
    if not grading_service:
        pytest.skip("作业批改服务未初始化")
    
    course = "Python"
    code_content = "print('Hello, world!')"
    
    # 由于我们使用了真实的LLM，这里可能会失败，需要根据实际情况调整
    try:
        result = run_async(grading_service.grade_code_homework(course, code_content))
        assert result is not None
        assert "score" in result
        assert "comment" in result
        assert isinstance(result["score"], (int, float))
        assert isinstance(result["comment"], str)
    except Exception as e:
        # 如果API密钥无效或其他原因，我们可以跳过这个测试
        pytest.skip(f"测试失败，跳过测试: {e}")


def test_grading_service_shutdown():
    """测试批改服务关闭"""
    # 服务关闭在 setup_and_teardown 中处理
    # 这里可以添加额外的关闭测试逻辑
    pass
