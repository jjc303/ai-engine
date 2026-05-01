"""认证工具模块

本模块提供API认证相关的工具函数。
"""

from fastapi import HTTPException, Header
from config.config import settings
from utils.logger import get_logger

# 创建日志记录器
logger = get_logger(__name__)


def verify_api_key(api_key: str = Header(...)):
    """验证API密钥
    
    Args:
        api_key: 从请求头中获取的API密钥
    
    Raises:
        HTTPException: 如果API密钥无效
    """
    if not settings.API_KEY:
        logger.error("API_KEY 未配置")
        raise HTTPException(
            status_code=500,
            detail={
                "code": 500,
                "message": "API_KEY 未配置"
            }
        )
    if api_key != settings.API_KEY:
        logger.warning(f"无效的API密钥: {api_key}")
        raise HTTPException(
            status_code=401,
            detail={
                "code": 401,
                "message": "无效的API密钥"
            }
        )
    return api_key
