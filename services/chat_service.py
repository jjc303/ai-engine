"""聊天服务模块。

负责组织课程答疑链路，主要职责包括：
1. 基于统一的 LLM 服务构建问答能力
2. 结合会话历史维护多轮上下文
3. 在可用时接入 RAG 检索增强回答质量
4. 将一轮问答结果完整写入会话历史
"""

from langchain_core.runnables.history import RunnableWithMessageHistory

from prompts import build_chat_prompt
from services.base import BaseService
from utils.async_utils import AsyncExecutionHelper
from utils.exceptions import ChatException, RAGException, SessionException


class ChatService(BaseService):
    """课程问答服务。"""

    def __init__(self):
        super().__init__()
        self.llm = None
        self.unified_chain = None
        self.rag_manager = None
        self.chain_with_history = None
        self.llm_service = None
        self.session_history = None

    def initialize(self) -> bool:
        """初始化对话服务。"""
        try:
            from services.service_manager import service_manager

            self.llm_service = service_manager.get_service("llm", require_initialized=True)
            if not self.llm_service:
                self._log_error("无法获取LLM服务实例")
                return False

            self.llm = self.llm_service.llm
            if not self.llm:
                self._log_error("LLM模型未初始化")
                return False

            self.session_history = service_manager.get_service("session_history", require_initialized=True)
            if not self.session_history:
                self._log_error("无法获取会话历史服务实例")
                return False

            self.unified_chain = build_chat_prompt() | self.llm

            self.rag_manager = service_manager.get_service("rag")
            if self.rag_manager and not service_manager.is_initialized("rag"):
                self._log_warning("RAG服务存在但尚未初始化，对话将先按无RAG模式运行")
                self.rag_manager = None
            if not self.rag_manager:
                self._log_warning("无法获取RAG服务实例，对话将不使用RAG增强")

            def get_session_history_wrapper(session_id: str):
                return self.session_history.get_history_obj(session_id)

            self.chain_with_history = RunnableWithMessageHistory(
                self.unified_chain,
                get_session_history_wrapper,
                input_messages_key="question",
                history_messages_key="chat_history",
            )

            self._log_info("对话服务初始化成功")
            return True
        except Exception as error:
            self._log_error("对话服务初始化失败", error)
            return False

    def health_check(self) -> dict:
        """健康检查。"""
        try:
            if not self.llm or not self.chain_with_history:
                return {"status": "error", "message": "模型未初始化"}

            if self.rag_manager:
                rag_health = self.rag_manager.health_check()
                if rag_health.get("status") != "ok":
                    return {"status": "warning", "message": f"RAG服务: {rag_health.get('message')}"}

            return {"status": "ok", "message": "对话服务运行正常"}
        except Exception as error:
            return {"status": "error", "message": str(error)}

    def shutdown(self):
        """关闭服务。"""
        try:
            self._log_info("关闭对话服务...")
            self.llm = None
            self.unified_chain = None
            self.rag_manager = None
            self.chain_with_history = None
            self._log_info("对话服务关闭成功")
        except Exception as error:
            self._log_error("关闭对话服务失败", error)

    def _refresh_rag_manager(self):
        """按需重新绑定 RAG 服务。"""
        if self.rag_manager:
            return self.rag_manager

        try:
            from services.service_manager import service_manager

            rag_manager = service_manager.get_service("rag", require_initialized=True)
            if rag_manager:
                self.rag_manager = rag_manager
                self._log_info("RAG服务已就绪，聊天服务恢复RAG增强能力")
        except Exception as error:
            self._log_warning(f"重新绑定RAG服务失败，将继续按无RAG模式运行: {str(error)}")

        return self.rag_manager

    def retrieve_context(self, question: str):
        """同步检索相关上下文。"""
        if not self._refresh_rag_manager():
            self._log_warning("RAG服务不可用，返回空上下文")
            return ""
        return self.rag_manager.retrieve_context(question)

    def _validate_chat_request(self, session_id: str, course: str, question: str):
        """统一校验对话请求参数。"""
        if not session_id:
            raise ChatException("会话ID不能为空", 400)
        if not course:
            raise ChatException("课程名称不能为空", 400)
        if not question:
            raise ChatException("问题内容不能为空", 400)

    def _build_context(self, question: str, use_rag: bool) -> str:
        """同步构建提示词上下文。"""
        if not use_rag:
            self._log_info("使用普通模式回答问题")
            return ""

        self._log_info("使用RAG模式回答问题")
        context = self.retrieve_context(question)
        if context:
            return f"\n\n参考知识库内容：\n{context}"
        return ""

    async def _abuild_context(self, question: str, use_rag: bool) -> str:
        """异步构建提示词上下文。"""
        if not use_rag:
            self._log_info("使用普通模式回答问题")
            return ""

        self._log_info("使用RAG模式回答问题")
        context = await self._aretrieve_context(question)
        if context:
            return f"\n\n参考知识库内容：\n{context}"
        return ""

    def _invoke_chain_with_history(self, session_id: str, course: str, question: str, context: str):
        """同步执行带历史的 LangChain 调用。"""
        return self.chain_with_history.invoke(
            {"course": course, "question": question, "context": context},
            config={"configurable": {"session_id": session_id}},
        )

    async def _aretrieve_context(self, question: str) -> str:
        """在线程中执行同步 RAG 检索。"""
        if not self._refresh_rag_manager():
            self._log_warning("RAG服务不可用，返回空上下文")
            return ""
        return await self.rag_manager.aretrieve_context(question)

    async def _ainvoke_chain_with_history(self, session_id: str, course: str, question: str, context: str):
        """在线程中执行同步 LangChain 调用。"""
        return await AsyncExecutionHelper.run_blocking(
            self._invoke_chain_with_history,
            session_id,
            course,
            question,
            context,
        )

    async def achat_with_rag_history(
        self,
        session_id: str,
        course: str,
        question: str,
        user_id: str = None,
        use_rag: bool = True,
    ):
        """异步版带历史和 RAG 的对话函数。"""
        try:
            self._validate_chat_request(session_id, course, question)
            context = await self._abuild_context(question, use_rag)
            response = await self._ainvoke_chain_with_history(session_id, course, question, context)
            answer = response.content
            await self.session_history.asave_chat_round(session_id, question, answer, course, user_id)
            return answer
        except Exception as error:
            self._log_error("对话失败", error)
            if isinstance(error, (ChatException, RAGException, SessionException)):
                raise
            raise ChatException(f"对话失败: {str(error)}")

    def chat_with_rag_history(
        self,
        session_id: str,
        course: str,
        question: str,
        user_id: str = None,
        use_rag: bool = True,
    ):
        """同步版带历史和 RAG 的对话函数。"""
        try:
            self._validate_chat_request(session_id, course, question)
            context = self._build_context(question, use_rag)
            response = self._invoke_chain_with_history(session_id, course, question, context)
            answer = response.content
            self.session_history.save_chat_round(session_id, question, answer, course, user_id)
            return answer
        except Exception as error:
            self._log_error("对话失败", error)
            if isinstance(error, (ChatException, RAGException, SessionException)):
                raise
            raise ChatException(f"对话失败: {str(error)}")
