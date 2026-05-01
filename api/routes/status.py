"""AI 引擎状态与健康检查接口。"""

from fastapi import APIRouter, Depends

from api.schemas.common import ApiResponse, success_response
from api.schemas.status import EngineStatusPayload, ServiceStatusItem
from config.config import settings
from services.service_manager import service_manager
from utils.auth import verify_api_key

router = APIRouter()


@router.get(
    "/status",
    summary="AI引擎状态接口",
    response_model=ApiResponse[EngineStatusPayload],
    description="""返回 AI 引擎整体状态摘要，以及各核心服务的运行状态明细。

**适用场景**：
- 查看主服务是否已启动
- 查看 RAG、OCR、LLM 等能力是否已初始化
- 快速定位哪些服务处于 warning 或 error 状态
- 直接读取 `summary` 字段，快速判断当前是否在降级运行
- 为前端状态页、运维面板或联调排障提供统一数据源
""",
)
async def get_engine_status(api_key: str = Depends(verify_api_key)):
    """获取 AI 引擎整体状态和各子服务明细。"""
    runtime_status = service_manager.get_runtime_status()

    payload = EngineStatusPayload(
        app_name=settings.APP_NAME,
        app_version=settings.APP_VERSION,
        generated_at=runtime_status["generated_at"],
        summary=runtime_status["summary"],
        overall_status=runtime_status["overall_status"],
        total_services=runtime_status["total_services"],
        initialized_services=runtime_status["initialized_services"],
        healthy_services=runtime_status["healthy_services"],
        warning_services=runtime_status["warning_services"],
        error_services=runtime_status["error_services"],
        degraded_services=runtime_status["degraded_services"],
        unavailable_services=runtime_status["unavailable_services"],
        services=[ServiceStatusItem(**item) for item in runtime_status["services"]],
    )
    return success_response(payload)
