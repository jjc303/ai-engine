"""作业批改服务模块。

本模块统一封装不同类型作业的批改流程，负责：
1. 组装文本与代码批改提示词
2. 结合会话历史和知识库上下文增强批改结果
3. 解析模型返回内容并整理为统一结构
4. 在图片批改场景下补充 OCR 坐标映射
"""

from prompts import build_code_grading_prompt, build_text_grading_prompt
from utils.exceptions import GradingException
from services.base import BaseService

import json
import difflib
import re
from typing import Any, Dict, List, Optional


class GradingService(BaseService):
    """作业批改服务。"""

    def __init__(self):
        """初始化作业批改服务"""
        super().__init__()
        self.llm_service = None
        self.session_history = None
        self.ocr_service = None
        self.rag_manager = None
        self.text_grading_prompt = None
        self.code_grading_prompt = None

    def initialize(self) -> bool:
        """初始化作业批改服务。"""
        try:
            from services.service_manager import service_manager

            # 模型服务是基础依赖
            self.llm_service = service_manager.get_service("llm", require_initialized=True)
            if not self.llm_service:
                self._log_error("无法获取LLM服务实例")
                return False

            # 会话历史服务
            self.session_history = service_manager.get_service("session_history", require_initialized=True)
            if not self.session_history:
                self._log_error("无法获取会话历史服务实例")
                return False

            # OCR 服务：允许降级
            self.ocr_service = service_manager.get_service("ocr", require_initialized=True)
            if not self.ocr_service:
                self._log_warning("无法获取OCR服务实例，图片批改功能将不可用")

            # RAG：增强能力，允许降级
            self.rag_manager = service_manager.get_service("rag")
            if not self.rag_manager:
                self._log_warning("无法获取RAG管理器实例，批改质量可能会受到影响")

            # 预构建 prompt 模板
            self.text_grading_prompt = build_text_grading_prompt()
            self.code_grading_prompt = build_code_grading_prompt()

            self._log_info("作业批改服务初始化成功")
            return True
        except Exception as e:
            self._log_error("作业批改服务初始化失败", e)
            return False

    def health_check(self) -> dict:
        """健康检查"""
        try:
            if not self.llm_service:
                return {"status": "error", "message": "LLM服务未初始化"}

            try:
                if hasattr(self.llm_service, "health_check"):
                    llm_health = self.llm_service.health_check()
                    if isinstance(llm_health, dict) and llm_health.get("status") != "ok":
                        return {
                            "status": "error",
                            "message": f"LLM服务异常: {llm_health.get('message', '未知错误')}"
                        }
                else:
                    if not getattr(self.llm_service, "llm", None):
                        return {"status": "error", "message": "LLM模型未初始化"}
            except Exception as e:
                return {"status": "error", "message": f"检查LLM服务健康状态失败: {str(e)}"}

            if not self.text_grading_prompt or not self.code_grading_prompt:
                return {"status": "error", "message": "Prompt模板未初始化"}

            return {"status": "ok", "message": "作业批改服务运行正常"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def shutdown(self):
        """关闭服务，释放资源"""
        try:
            self._log_info("关闭作业批改服务...")
            self.text_grading_prompt = None
            self.code_grading_prompt = None
            self._log_info("作业批改服务关闭成功")
        except Exception as e:
            self._log_error("关闭作业批改服务失败", e)

    async def _asave_comment_to_history(
        self,
        session_id: Optional[str],
        comment: str,
        course: str,
        user_id: Optional[str]
    ):
        """保存批语到会话历史"""
        if self.session_history and session_id and comment:
            try:
                await self.session_history.asave_ai_message(session_id, comment, course, user_id)
            except Exception as e:
                self._log_warning(f"保存批语到历史失败: {str(e)}")

    async def _aget_history_text(self, session_id: Optional[str], limit: int = 20) -> str:
        """获取历史消息文本"""
        if not self.session_history or not session_id:
            return ""
        return await self.session_history.aget_history_text(session_id, limit)

    async def _aretrieve_context(self, retrieve_text: str) -> str:
        """执行 RAG 检索"""
        if not self.rag_manager or not retrieve_text:
            return ""
        return await self.rag_manager.aretrieve_context(retrieve_text)

    def _safe_preview(self, text: Optional[str], max_len: int = 200) -> str:
        """用于日志打印的安全预览文本"""
        if not text:
            return ""
        text = str(text).replace("\n", "\\n")
        if len(text) <= max_len:
            return text
        return text[:max_len] + "..."

    def _coerce_score(self, value: Any) -> float:
        """将 score 尽量转为数值，失败则返回 -1"""
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                return -1
        return -1

    def _extract_json_candidate(self, text: str) -> str:
        """从模型返回文本中提取最可能的 JSON 对象字符串。

        优先顺序：
        1. 直接整段就是 JSON
        2. ```json ... ``` 代码块
        3. 扫描并提取第一个完整的 {...} 对象
        """
        text = text.strip()

        # 1) 整段直接就是 JSON
        try:
            json.loads(text)
            return text
        except Exception:
            pass

        # 2) 提取 markdown json 代码块
        fenced_match = re.search(r"```json\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if fenced_match:
            candidate = fenced_match.group(1).strip()
            json.loads(candidate)  # 这里故意让异常往外抛
            return candidate

        # 3) 扫描首个完整 JSON 对象
        start = text.find("{")
        if start == -1:
            raise json.JSONDecodeError("未找到JSON对象起始符号 '{'", text, 0)

        depth = 0
        in_string = False
        escape = False
        end = -1

        for i in range(start, len(text)):
            ch = text[i]

            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break

        if end == -1:
            raise json.JSONDecodeError("未找到完整JSON对象结束符号 '}'", text, start)

        candidate = text[start:end + 1].strip()
        json.loads(candidate)  # 验证
        return candidate

    def _load_json_payload(self, result: str) -> Dict[str, Any]:
        """优先直接解析，失败时尝试从文本中提取 JSON 对象。"""
        if not isinstance(result, str):
            raise TypeError("模型返回结果必须是字符串")

        candidate = self._extract_json_candidate(result)
        payload = json.loads(candidate)

        if not isinstance(payload, dict):
            raise ValueError("模型返回结果不是JSON对象(dict)")

        return payload

    def _normalize_grading_result(self, grading_result: Dict[str, Any]) -> Dict[str, Any]:
        """规范化批改结果结构"""
        # 兼容 comments -> comment
        if "comments" in grading_result and "comment" not in grading_result:
            grading_result["comment"] = grading_result.pop("comments")

        # 统一字段默认值
        grading_result.setdefault("comment", "")
        grading_result.setdefault("annotations", [])
        grading_result.setdefault("suggestions", [])

        # 兜底类型修正
        if not isinstance(grading_result["comment"], str):
            grading_result["comment"] = str(grading_result["comment"])

        if not isinstance(grading_result["annotations"], list):
            grading_result["annotations"] = []

        if not isinstance(grading_result["suggestions"], list):
            grading_result["suggestions"] = []

        # score 规范化
        score = self._coerce_score(grading_result.get("score"))
        grading_result["score"] = score if score >= 0 else 0

        # success 判定：核心字段合法即可
        grading_result["success"] = bool(grading_result["comment"] or grading_result["annotations"] or grading_result["suggestions"])

        return grading_result

    def _parse_grading_result(self, result: str) -> Dict[str, Any]:
        """解析模型批改结果"""
        try:
            grading_result = self._load_json_payload(result)
            grading_result = self._normalize_grading_result(grading_result)
            return grading_result

        except (json.JSONDecodeError, TypeError, ValueError) as e:
            self._log_error("批改结果解析失败", e)
            return {
                "score": 0,
                "comment": f"批改失败：结果解析错误 - {str(e)}",
                "annotations": [],
                "suggestions": [],
                "success": False
            }
        except Exception as e:
            self._log_error("批改结果解析出现未知错误", e)
            return {
                "score": 0,
                "comment": f"批改失败：未知解析错误 - {str(e)}",
                "annotations": [],
                "suggestions": [],
                "success": False
            }

    def _map_error_to_coordinates(self, annotations: List[dict], ocr_items: List[dict]) -> List[dict]:
        """将批注中的 position 文本映射到 OCR 坐标"""
        if not annotations or not ocr_items:
            return annotations

        mapped_annotations = []

        for annotation in annotations:
            position = str(annotation.get("position", "") or "").strip()
            content = str(annotation.get("content", "") or "").strip()
            annotation_type = annotation.get("type", "")

            best_match = None
            best_score = 0.0

            for item in ocr_items:
                item_text = str(item.get("text", "") or "").strip()
                if not item_text:
                    continue

                score = 0.0

                # position 命中权重更高
                if position and position in item_text:
                    score += 0.7

                # content 只作为辅助
                if content and content in item_text:
                    score += 0.2

                # 编辑距离相似度作为补充
                if position:
                    edit_score = difflib.SequenceMatcher(None, position, item_text).ratio()
                    score = max(score, edit_score)

                # 更短的文本降低误匹配容忍度
                if position and len(position) <= 2:
                    score *= 0.8

                if score > best_score:
                    best_score = score
                    best_match = item

            mapped_annotation = {
                "position": position,
                "content": content,
                "type": annotation_type
            }

            if best_match and best_score >= 0.55:
                coordinates = None
                for coord_key in ("bbox", "position", "coordinates", "rect"):
                    if coord_key in best_match:
                        coordinates = best_match.get(coord_key)
                        break
                if coordinates:
                    mapped_annotation["coordinates"] = coordinates

            mapped_annotations.append(mapped_annotation)

        return mapped_annotations

    async def _build_common_context(
        self,
        session_id: Optional[str],
        retrieve_text: str
    ) -> Dict[str, str]:
        """构建历史对话与 RAG 上下文"""
        history_text = ""
        context = ""

        if self.session_history and session_id:
            try:
                history_text = await self._aget_history_text(session_id, limit=20)
                max_history_chars = 4000
                if len(history_text) > max_history_chars:
                    history_text = history_text[-max_history_chars:]
                    self._log_warning(f"历史消息过长，已截断至最后 {max_history_chars} 字符")
            except Exception as e:
                self._log_warning(f"获取历史对话失败: {str(e)}")

        if self.rag_manager and retrieve_text:
            try:
                related_knowledge = await self._aretrieve_context(retrieve_text)
                if related_knowledge:
                    context = related_knowledge
            except Exception as e:
                self._log_warning(f"检索相关知识失败: {str(e)}")

        return {
            "history_text": history_text,
            "context": context
        }

    async def _grade_homework_core(
        self,
        *,
        course: str,
        content: str,
        session_id: Optional[str],
        user_id: Optional[str],
        question: Optional[str],
        prompt_template: str,
        content_field_name: str,
        log_label: str
    ) -> Dict[str, Any]:
        """统一的文本/代码批改核心逻辑"""
        if not course:
            raise GradingException("课程名称不能为空", 400)
        if not content:
            raise GradingException(f"{log_label}内容不能为空", 400)
        if not prompt_template:
            raise GradingException("作业批改服务未初始化，prompt 模板不存在", 500)
        if not self.llm_service:
            raise GradingException("LLM服务未初始化", 500)

        self._log_info(f"批改{log_label}作业课程: {course}")
        self.logger.debug(f"{log_label}内容预览: {self._safe_preview(content)}")

        retrieve_text = question if question else content
        common_context = await self._build_common_context(session_id, retrieve_text)

        prompt_input = {
            "course": course,
            "context": common_context["context"],
            "history_text": common_context["history_text"],
            content_field_name: content,
        }

        prompt = prompt_template.format(**prompt_input)

        result = await self.llm_service.ainvoke(prompt)
        self.logger.debug(f"模型返回预览: {self._safe_preview(result, max_len=500)}")

        grading_result = self._parse_grading_result(result)

        if grading_result.get("success"):
            await self._asave_comment_to_history(
                session_id=session_id,
                comment=grading_result.get("comment", ""),
                course=course,
                user_id=user_id,
            )

        return grading_result

    async def grade_text_homework(
        self,
        course: str,
        homework_content: str,
        session_id: str = None,
        user_id: str = None,
        question: str = None
    ):
        """批改文本作业"""
        try:
            return await self._grade_homework_core(
                course=course,
                content=homework_content,
                session_id=session_id,
                user_id=user_id,
                question=question,
                prompt_template=self.text_grading_prompt,
                content_field_name="homework_content",
                log_label="文本"
            )
        except Exception as e:
            self._log_error("批改文本作业失败", e)
            if isinstance(e, GradingException):
                raise
            raise GradingException(f"批改失败：{str(e)}")

    async def grade_code_homework(
        self,
        course: str,
        code_content: str,
        session_id: str = None,
        user_id: str = None,
        question: str = None
    ):
        """批改代码作业"""
        try:
            return await self._grade_homework_core(
                course=course,
                content=code_content,
                session_id=session_id,
                user_id=user_id,
                question=question,
                prompt_template=self.code_grading_prompt,
                content_field_name="code_content",
                log_label="代码"
            )
        except Exception as e:
            self._log_error("批改代码作业失败", e)
            if isinstance(e, GradingException):
                raise
            raise GradingException(f"批改失败：{str(e)}")

    async def grade_image_homework(
        self,
        course: str,
        image_bytes: bytes,
        session_id: str = None,
        user_id: str = None,
        question: str = None
    ):
        """批改图片作业"""
        try:
            if not course:
                raise GradingException("课程名称不能为空", 400)
            if not image_bytes:
                raise GradingException("图片数据不能为空", 400)

            self._log_info(f"批改图片作业课程: {course}")

            if not self.ocr_service:
                raise GradingException("OCR服务未初始化，无法批改图片作业", 500)

            ocr_result = await self.ocr_service.recognize_text(image_bytes)

            if not ocr_result:
                raise GradingException("OCR识别失败，返回结果为空", 400)

            actual_result = ocr_result
            if isinstance(ocr_result, dict) and "data" in ocr_result:
                actual_result = ocr_result.get("data", {})

            if isinstance(actual_result, dict):
                self.logger.debug(f"OCR结果结构: {list(actual_result.keys())}")

            homework_content = ""
            if isinstance(actual_result, dict):
                homework_content = str(actual_result.get("text", "") or "").strip()

            if not homework_content:
                raise GradingException("OCR识别失败，未提取到文本", 400)

            self.logger.debug(f"OCR识别文本预览: {self._safe_preview(homework_content)}")

            grading_result = await self.grade_text_homework(
                course=course,
                homework_content=homework_content,
                session_id=session_id,
                user_id=user_id,
                question=question
            )

            ocr_items = []
            if isinstance(actual_result, dict):
                ocr_items = actual_result.get("items", []) or []

            if ocr_items:
                grading_result["ocr_items"] = ocr_items
                annotations = grading_result.get("annotations", [])
                if annotations:
                    grading_result["annotations"] = self._map_error_to_coordinates(annotations, ocr_items)

            return grading_result

        except Exception as e:
            self._log_error("批改图片作业失败", e)
            if isinstance(e, GradingException):
                raise
            raise GradingException(f"批改图片作业失败：{str(e)}")