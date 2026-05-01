"""多轮对话接口。

本模块负责接收课程答疑请求，并调用聊天服务生成回答。
它保持路由层轻量，只做参数校验、服务转发和响应包装。
"""

from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from api.dependencies import get_required_service
from api.schemas.common import ApiResponse, success_response
from utils.auth import verify_api_key

# 路由定义
router = APIRouter()


class ChatRequest(BaseModel):
    """多轮对话请求参数。"""

    session_id: str  # 会话ID，用于串联历史上下文
    course: str  # 课程名称
    question: str  # 当前提问内容
    user_id: str = None  # 用户ID，可选
    use_rag: bool = True  # 是否启用 RAG 增强


class ChatAnswerData(BaseModel):
    """多轮对话响应数据。"""

    session_id: str
    course: str
    question: str
    user_id: Optional[str] = None
    use_rag: bool
    answer: str


@router.post("/answer", 
    summary="多轮对话接口", 
    response_model=ApiResponse[ChatAnswerData],
    description="""支持课程答疑的多轮对话接口，可保持对话上下文。

**功能说明**：
- 支持多轮对话，通过session_id保持上下文
- 可选择是否使用RAG检索增强回答质量
- 适用于课程答疑场景

**请求示例**：
```json
{
  "session_id": "session_001",
  "course": "数据结构",
  "question": "什么是二叉树？",
  "user_id": "student_001",
  "use_rag": true
}
```

**响应示例**：
```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "session_id": "session_001",
    "course": "数据结构",
    "question": "什么是二叉树？",
    "user_id": "student_001",
    "use_rag": true,
    "answer": "二叉树是一种树形数据结构，每个节点最多有两个子节点..."
  }
}
```
""")
async def agent_answer(request: ChatRequest, api_key: str = Depends(verify_api_key)):
    """处理多轮对话请求并返回统一格式的回答结果。"""

    # 路由层统一通过 helper 获取服务，减少重复的 503 判空逻辑。
    chat_service = get_required_service("chat", "聊天服务")

    # 具体的多轮上下文管理、RAG 检索和落库流程都在服务层完成。
    answer = await chat_service.achat_with_rag_history(
        request.session_id,
        request.course,
        request.question,
        request.user_id,
        request.use_rag,
    )
    return success_response(
        ChatAnswerData(
            session_id=request.session_id,
            course=request.course,
            question=request.question,
            user_id=request.user_id,
            use_rag=request.use_rag,
            answer=answer,
        )
    )
