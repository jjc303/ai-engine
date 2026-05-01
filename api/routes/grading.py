"""作业批改接口模块

本模块提供作业批改相关的API接口，支持文本和代码作业的批改。
"""

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from api.dependencies import get_required_service
from api.schemas.common import ApiResponse, success_response
from utils.auth import verify_api_key
from utils.logger import get_logger

# 创建路由器
router = APIRouter()

# 创建日志记录器
logger = get_logger(__name__)

# 常量定义
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}
GRADING_TIMEOUT = 60  # 批改超时时间（秒）


# 数据模型定义
class TextHomeworkRequest(BaseModel):
    """文本作业批改请求模型"""
    course: str = Field(..., description="课程名称")
    homework_content: str = Field(..., description="作业内容")
    session_id: Optional[str] = Field(None, description="会话ID，用于历史记录和多轮对话")
    user_id: Optional[str] = Field(None, description="用户ID")
    question: Optional[str] = Field(None, description="题目内容，用于增强RAG检索")


class CodeHomeworkRequest(BaseModel):
    """代码作业批改请求模型"""
    course: str = Field(..., description="课程名称")
    code_content: str = Field(..., description="代码内容")
    session_id: Optional[str] = Field(None, description="会话ID，用于历史记录和多轮对话")
    user_id: Optional[str] = Field(None, description="用户ID")
    question: Optional[str] = Field(None, description="题目内容，用于增强RAG检索")


class Annotation(BaseModel):
    position: Optional[str] = None
    line_number: Optional[int] = None
    content: str
    type: str
    coordinates: Optional[Any] = None


class GradingResult(BaseModel):
    score: float
    comment: str
    annotations: List[Annotation] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    success: bool
    ocr_items: Optional[List[Dict[str, Any]]] = None


async def _grade_with_timeout(grading_func, *args, **kwargs):
    """带超时的批改调用
    
    Args:
        grading_func: 批改函数
        *args: 位置参数
        **kwargs: 关键字参数
    
    Returns:
        批改结果
    
    Raises:
        HTTPException: 超时或批改失败
    """
    try:
        result = await asyncio.wait_for(
            grading_func(*args, **kwargs),
            timeout=GRADING_TIMEOUT
        )
        return result
    except asyncio.TimeoutError:
        logger.error(f"批改超时，超过 {GRADING_TIMEOUT} 秒")
        raise HTTPException(status_code=504, detail=f"批改超时，请稍后重试或简化作业内容")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"批改失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"批改失败: {str(e)}")


@router.post("/grade/text", 
    summary="文本作业批改接口", 
    response_model=ApiResponse[GradingResult],
    response_model_exclude_none=True,
    description="""批改文本类作业，提供详细的评分和批注。

**功能说明**：
- 对文本作业进行评分
- 提供详细的批注和改进建议
- 支持多轮对话，利用历史上下文
- 适用于作文、简答题等文本类作业

**请求示例**：
```json
{
  "course": "语文",
  "homework_content": "《背影》中父亲的形象分析：父亲是一个平凡而伟大的人。他虽然不善言辞，但对儿子的爱却体现在细微的行动中。比如送儿子去车站时，他坚持要为儿子买橘子，尽管自己行动不便，还是艰难地爬过月台。这个细节展现了父亲对儿子的深沉爱意。父亲的形象是中国传统父亲的典型代表，他用实际行动表达爱，而不是用言语。",
  "session_id": "user_123_session_456",
  "user_id": "user_123",
  "question": "分析《背影》中父亲的形象"
}
```

**响应示例**：
```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "score": 85,
    "comment": "分析较为深入，能够抓住父亲形象的核心特征",
    "annotations": [
      {
        "position": "开头部分",
        "content": "分析深入，见解独到",
        "type": "strength"
      }
    ],
    "suggestions": ["可以进一步结合时代背景进行分析"],
    "success": true
  }
}
```
""")
async def grade_text(request: TextHomeworkRequest, api_key: str = Depends(verify_api_key)):
    """文本作业批改接口
    
    Args:
        request: 文本作业请求，包含课程名称、作业内容、会话ID等
    
    Returns:
        批改结果，包含评分、批注和改进建议
    """
    # 统一通过 helper 获取已初始化服务，减少重复判空逻辑。
    grading_service = get_required_service("grading", "作业批改服务")
    
    # 调用文本作业批改函数（带超时）
    result = await _grade_with_timeout(
        grading_service.grade_text_homework,
        course=request.course,
        homework_content=request.homework_content,
        session_id=request.session_id,
        user_id=request.user_id,
        question=request.question
    )
    return success_response(GradingResult(**result))


@router.post("/grade/code", 
    summary="代码作业批改接口", 
    response_model=ApiResponse[GradingResult],
    response_model_exclude_none=True,
    description="""批改代码类作业，提供详细的评分和代码优化建议。

**功能说明**：
- 对代码作业进行评分
- 检查代码语法和逻辑错误
- 提供代码优化建议
- 支持多轮对话，利用历史上下文
- 适用于编程作业、算法题等

**请求示例**：
```json
{
  "course": "Python编程",
  "code_content": "def factorial(n):\\n    if n <= 1:\\n        return 1\\n    return n * factorial(n-1)",
  "session_id": "user_123_session_456",
  "user_id": "user_123",
  "question": "实现阶乘函数"
}
```

**响应示例**：
```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "score": 90,
    "comment": "代码逻辑正确，实现了递归算法",
    "annotations": [
      {
        "position": "函数定义",
        "content": "递归实现简洁",
        "type": "strength"
      }
    ],
    "suggestions": [
      "考虑添加输入参数的类型检查",
      "可以使用尾递归优化"
    ],
    "success": true
  }
}
```
""")
async def grade_code(request: CodeHomeworkRequest, api_key: str = Depends(verify_api_key)):
    """代码作业批改接口
    
    Args:
        request: 代码作业请求，包含课程名称、代码内容、会话ID等
    
    Returns:
        批改结果，包含评分、批注和改进建议
    """
    # 统一通过 helper 获取已初始化服务，减少重复判空逻辑。
    grading_service = get_required_service("grading", "作业批改服务")
    
    # 调用代码作业批改函数（带超时）
    result = await _grade_with_timeout(
        grading_service.grade_code_homework,
        course=request.course,
        code_content=request.code_content,
        session_id=request.session_id,
        user_id=request.user_id,
        question=request.question
    )
    return success_response(GradingResult(**result))


@router.post("/grade/image", 
    summary="图片作业批改接口", 
    response_model=ApiResponse[GradingResult],
    response_model_exclude_none=True,
    description="""批改图片类作业，先进行OCR识别，再进行文本批改。

**功能说明**：
- 对图片作业进行OCR文本识别
- 对识别后的文本进行批改
- 提供详细的评分和批注
- 支持多轮对话，利用历史上下文
- 适用于手写作业、试卷等图片类作业

**请求限制**：
- 文件大小限制：10MB
- 支持格式：JPEG、PNG、JPG、WebP

**请求示例**：
- 使用 multipart/form-data 格式上传图片文件
- 提供 course 参数指定课程名称
- 可选提供 session_id 和 user_id 用于历史记录

**响应示例**：
```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "score": 80,
    "comment": "识别和批改完成",
    "annotations": [
      {
        "position": "第2行",
        "content": "计算过程正确，但结果有误",
        "type": "error",
        "coordinates": [100, 200, 300, 250]
      }
    ],
    "suggestions": ["注意计算的准确性"],
    "success": true
  }
}
```
""")
async def grade_image(
    course: str,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    file: UploadFile = File(...),
    api_key: str = Depends(verify_api_key)
):
    """图片作业批改接口
    
    Args:
        course: 课程名称
        session_id: 会话ID，用于历史记录和多轮对话
        user_id: 用户ID
        file: 上传的图片文件
    
    Returns:
        批改结果，包含评分、批注和改进建议
    """
    # 统一通过 helper 获取已初始化服务，减少重复判空逻辑。
    grading_service = get_required_service("grading", "作业批改服务")
    
    # 校验文件类型
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400, 
            detail=f"不支持的文件类型: {file.content_type}。仅支持: {', '.join(ALLOWED_IMAGE_TYPES)}"
        )
    
    # 读取图片文件内容
    image_bytes = await file.read()
    
    # 校验文件大小
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400, 
            detail=f"文件过大: {len(image_bytes) / 1024 / 1024:.2f}MB，最大允许: {MAX_FILE_SIZE / 1024 / 1024}MB"
        )
    
    # 调用图片作业批改函数（带超时）
    result = await _grade_with_timeout(
        grading_service.grade_image_homework,
        course=course,
        image_bytes=image_bytes,
        session_id=session_id,
        user_id=user_id
    )
    return success_response(GradingResult(**result))
