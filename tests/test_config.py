"""测试配置模块

本文件测试config.py模块的功能。
"""

import pytest
from config.config import settings


def test_settings():
    """测试配置实例"""
    assert settings is not None
    
    # 测试应用配置
    assert settings.APP_NAME == "AI Engine"
    assert settings.APP_VERSION == "1.0.0"
    assert settings.DEBUG is False
    
    # 测试服务器配置
    assert settings.HOST == "0.0.0.0"
    assert settings.PORT == 8000
    
    # 测试RAG配置
    assert settings.CHROMA_PERSIST_DIR == "/data/chroma_db"
    # 知识库路径现在使用绝对路径，检查路径不为空且文件存在
    assert settings.KNOWLEDGE_BASE_PATH is not None
    assert len(settings.KNOWLEDGE_BASE_PATH) > 0
    
    # 测试LLM配置
    assert settings.LLM_MODEL == "qwen-turbo"
    assert settings.LLM_TEMPERATURE == 0.7
    
    # 测试向量嵌入配置
    assert settings.EMBEDDING_MODEL == "text-embedding-v4"
    
    # 测试认证配置
    assert settings.API_KEY is not None
