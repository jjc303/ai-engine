"""题目难度评级接口。

本模块负责接收题目难度评估请求，并调用难度评级服务生成评级结果。
它保持路由层轻量，只做参数校验、服务转发和响应包装。
"""

from typing import Any, List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from api.dependencies import get_required_service
from api.schemas.common import ApiResponse, success_response
from utils.auth import verify_api_key

router = APIRouter()


class DifficultyRequest(BaseModel):
    """题目难度评级请求参数。"""

    questions: List[dict[str, Any]] = Field(..., description="待评估的题目列表，每个题目包含题目内容、选项等信息")


class DifficultyResult(BaseModel):
    """题目难度评级响应数据。"""

    success: bool  # 是否评级成功
    subject: Optional[str] = None  # 题目所属学科
    difficulty: Optional[float] = None  # 难度值，范围 0-1
    level: Optional[int] = None  # 难度等级，1-4
    error: Optional[str] = None  # 错误信息，如有

    cache_hit: bool = False  # 是否命中缓存
    fallback_used: bool = False  # 是否使用兜底逻辑
    fallback_reasons: List[str] = Field(default_factory=list)  # 兜底原因列表
    embedding_status: Optional[str] = None  # ok / fallback_zero / failed
    subject_source: Optional[str] = None  # input / normalized / default


@router.post(
    "/difficulty",
    summary="题目难度评级接口",
    response_model=ApiResponse[List[DifficultyResult]],
    description="""评估题目难度等级，内部使用百炼 embedding 模型和 XGBoost 模型。

**功能说明**：
- 支持批量评估多个题目的难度
- 自动识别题目所属学科
- 返回难度值和难度等级
- 适用于题库建设、试卷生成等场景

**请求示例**：
```json
{
  "questions": [
    {
      "question_text": "什么是二叉树？",
      "options": [
        "A. 每个节点最多有两个子节点的树",
        "B. 每个节点有且只有两个子节点的树",
        "C. 每个节点最多有三个子节点的树",
        "D. 每个节点有且只有三个子节点的树"
      ],
      "answer": "A"
    }
  ]
}
```

**响应示例**：
```json
{
  "code": 200,
  "msg": "success",
  "data": [
    {
      "success": true,
      "subject": "数据结构",
      "difficulty": 0.3,
      "level": 2,
      "error": null,
      "cache_hit": false,
      "fallback_used": true,
      "fallback_reasons": ["default_subject"],
      "embedding_status": "ok",
      "subject_source": "default"
    }
  ]
}
```
"""
)
async def rank_question_difficulty(request: DifficultyRequest, api_key: str = Depends(verify_api_key)):
    """处理题目难度评级请求并返回统一格式的评级结果。"""

    # 路由层统一通过 helper 获取服务，减少重复的 503 判空逻辑。
    difficulty_service = get_required_service("difficulty", "难度评级服务")

    # 具体的难度评级逻辑在服务层完成。
    results = await difficulty_service.arank_difficulty(request.questions)
    return success_response([DifficultyResult(**result) for result in results])