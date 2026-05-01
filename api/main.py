"""AI 引擎 FastAPI 主应用入口。

负责：
1. 创建 FastAPI 应用实例
2. 管理服务生命周期
3. 注册各业务路由
4. 统一异常响应格式
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from utils.async_utils import AsyncExecutionHelper
from utils.logger import get_logger
from utils.exceptions import handle_exception
from config.config import settings

# 导入子模块路由
from api.routes.chat import router as chat_router
from api.routes.grading import router as grading_router
from api.routes.difficulty import router as difficulty_router
from api.routes.ocr import router as ocr_router
from api.routes.status import router as status_router

# 创建日志记录器
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理
    
    使用 lifespan 统一管理启动和关闭流程，避免重复初始化。
    """
    import asyncio
    
    # 启动时初始化
    logger.info("正在初始化所有服务...")
    try:
        # 将同步初始化逻辑放入后台线程，避免阻塞事件循环。
        from services.service_manager import service_manager
        await AsyncExecutionHelper.run_blocking(service_manager.initialize_all)
        logger.info("所有服务初始化完成")
    except Exception as e:
        logger.error(f"服务初始化失败: {str(e)}")
        # 初始化失败不阻止应用启动，后续请求仍可通过状态接口排查。
    
    yield
    
    # 关闭时清理
    logger.info("应用正在关闭...")
    try:
        from services.service_manager import service_manager
        await AsyncExecutionHelper.run_blocking(service_manager.shutdown_all)
        logger.info("所有服务关闭完成")
    except Exception as e:
        logger.error(f"服务关闭失败: {str(e)}")


# 创建 FastAPI 应用实例
app = FastAPI(
    title=settings.APP_NAME,
    description="""AI 引擎 API 接口

## 功能说明
本 API 提供以下核心能力：

1. **多轮对话** - 支持课程答疑，保持对话上下文
2. **作业批改** - 支持文本和代码作业的批改
3. **难度评级** - 评估题目难度等级
4. **OCR识别** - 识别图片中的文本内容
5. **运行状态** - 查看 AI 引擎与各服务的运行状态

## 认证方式
所有 API 接口都需要在请求头中添加 `api-key` 字段进行认证。

## 响应格式
所有 API 响应都采用统一格式：
```json
{
  "code": 200,
  "msg": "success",
  "data": {...}
}
```

## 错误处理
错误响应格式：
```json
{
  "code": 400,
  "msg": "错误信息",
  "data": null
}
```

## 状态排查
可通过 `/api/agent/status` 查看：
- 当前整体状态摘要
- 哪些服务正在降级或不可用
- 每个服务的健康状态、依赖、最近错误和诊断信息

这对联调、部署排障和前端状态展示都更直接。
""",
    version=settings.APP_VERSION,
    lifespan=lifespan,
    root_path="/ai"
)

@app.get("/")
def read_root():
    return {"message": "Hello from AI Engine"}


# 全局异常处理
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理器
    
    返回统一格式的错误响应：`{"code": ..., "msg": ..., "data": null}`
    """
    logger.error(f"全局异常: {str(exc)}", exc_info=True)
    http_exception = handle_exception(exc)
    
    # 统一响应格式，避免各路由返回风格不一致。
    error_response = {
        "code": http_exception.status_code,
        "msg": http_exception.detail.get("message", "Unknown error"),
        "data": None
    }
    
    return JSONResponse(
        status_code=http_exception.status_code,
        content=error_response
    )


# 注册子模块路由
app.include_router(chat_router, prefix="/api/agent")
app.include_router(grading_router, prefix="/api/agent")
app.include_router(difficulty_router, prefix="/api/agent")
app.include_router(ocr_router, prefix="/api/agent")
app.include_router(status_router, prefix="/api/agent")


if __name__ == '__main__':
    """本地开发入口。"""
    import uvicorn
    uvicorn.run("api.main:app", host=settings.HOST, port=settings.PORT, reload=True)
