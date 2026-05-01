"""服务管理器模块。

统一负责：
1. 服务注册
2. 依赖初始化
3. 健康检查
4. 关闭与状态汇总
"""

from datetime import datetime, timezone
from typing import Dict, List, Optional, Set

from config.config import settings
from services.base import BaseService
from services.difficulty_service import DifficultyRanker
from services.embedding_service import EmbeddingService
from services.grading import GradingService
from services.llm_service import LLMService
from services.ocr_service import OCRService
from services.chat_service import ChatService
from services.rag.manager import RAGManager
from services.session_history import SessionHistoryCache
from utils.async_utils import AsyncExecutionHelper
from utils.logger import get_logger


class ServiceManager:
    """服务管理器
    
    负责管理所有服务的生命周期、依赖关系和运行状态。
    """
    
    def __init__(self):
        """初始化服务管理器"""
        self._services: Dict[str, BaseService] = {}
        # 显式记录服务依赖，避免只靠注册顺序隐式初始化。
        self._dependencies: Dict[str, List[str]] = {}
        # 记录服务当前是否已完成 initialize，供路由和其他服务判断可用性。
        self._initialized: Dict[str, bool] = {}
        # 记录成功初始化顺序，关闭时按逆序释放资源更安全。
        self._init_order: List[str] = []
        # 记录服务最近一次生命周期事件，便于状态接口排障。
        self._last_event: Dict[str, str] = {}
        # 记录服务最近一次错误信息，便于状态接口快速定位问题。
        self._recent_error: Dict[str, Optional[str]] = {}
        self._logger = get_logger(__name__)
        self._initialize_default_services()
    
    def _initialize_default_services(self):
        """初始化默认服务"""
        embedding_service = EmbeddingService()
        self.register_service("embedding", embedding_service)

        # 创建LLM服务
        llm_service = LLMService()
        self.register_service("llm", llm_service)
        
        # 创建聊天服务
        chat_service = ChatService()
        # chat 依赖大模型和会话历史，初始化前必须先准备好这两个基础能力。
        self.register_service("chat", chat_service, dependencies=["llm", "session_history"])
        
        # 创建作业批改服务
        grading_service = GradingService()
        # 批改链路会同时调用 LLM、会话历史和 OCR，因此这里统一声明依赖。
        self.register_service("grading", grading_service, dependencies=["llm", "session_history", "ocr"])
        
        # 创建难度评级服务
        difficulty_ranker = DifficultyRanker()
        self.register_service("difficulty", difficulty_ranker, dependencies=["embedding"])
        
        # 创建OCR服务
        ocr_service = OCRService()
        self.register_service("ocr", ocr_service)
        
        # 创建RAG服务（独立初始化，不依赖Chat服务）
        rag_manager = RAGManager()
        self.register_service("rag", rag_manager, dependencies=["embedding"])
        
        # 创建会话历史服务
        history_cache = SessionHistoryCache()
        self.register_service("session_history", history_cache)
    
    def register_service(
        self,
        name: str,
        service: BaseService,
        dependencies: Optional[List[str]] = None,
    ):
        """注册服务
        
        Args:
            name: 服务名称
            service: 服务实例
        """
        if not isinstance(service, BaseService):
            raise ValueError(f"服务必须继承自BaseService: {service}")
        
        self._services[name] = service
        self._dependencies[name] = list(dependencies or [])
        self._initialized[name] = False
        self._last_event[name] = "registered"
        self._recent_error[name] = None
        self._logger.info(f"服务注册成功: {name}")
    
    def get_service(self, name: str, require_initialized: bool = False) -> Optional[BaseService]:
        """获取服务
        
        Args:
            name: 服务名称
        
        Returns:
            Optional[BaseService]: 服务实例
        """
        service = self._services.get(name)
        if not service:
            return None
        # 调用方需要“可直接使用”的服务时，这里会兜底触发依赖初始化。
        if require_initialized and not self.initialize_service(name):
            return None
        return service

    def is_initialized(self, name: str) -> bool:
        """检查服务是否已经初始化。"""
        return bool(self._initialized.get(name))

    def get_service_dependencies(self, name: str) -> List[str]:
        """获取服务声明的依赖列表。"""
        return list(self._dependencies.get(name, []))

    def initialize_service(self, name: str, initializing: Optional[Set[str]] = None) -> bool:
        """按依赖关系初始化单个服务。"""
        service = self._services.get(name)
        if not service:
            self._logger.error(f"服务不存在: {name}")
            return False

        if self._initialized.get(name):
            return True

        local_initializing = initializing or set()
        # 用当前递归路径检测循环依赖，避免服务之间互相初始化导致死循环。
        if name in local_initializing:
            raise RuntimeError(f"检测到循环依赖: {name}")

        local_initializing.add(name)
        try:
            # 先把依赖全部初始化成功，再初始化当前服务。
            for dependency in self._dependencies.get(name, []):
                if not self.initialize_service(dependency, local_initializing):
                    self._last_event[name] = "dependency_failed"
                    self._recent_error[name] = f"依赖初始化失败: {dependency}"
                    self._logger.error(f"服务依赖初始化失败: {name} <- {dependency}")
                    return False

            initialized = service.initialize()
            self._initialized[name] = bool(initialized)
            if initialized:
                if name not in self._init_order:
                    self._init_order.append(name)
                self._last_event[name] = "initialized"
                self._recent_error[name] = None
                self._logger.info(f"服务初始化成功: {name}")
                return True

            self._last_event[name] = "initialize_failed"
            self._recent_error[name] = "服务初始化返回False"
            self._logger.error(f"服务初始化失败: {name}")
            return False
        except Exception as e:
            self._logger.error(f"服务初始化异常: {name}, 错误: {str(e)}")
            self._initialized[name] = False
            self._last_event[name] = "initialize_failed"
            self._recent_error[name] = str(e)
            return False
        finally:
            local_initializing.discard(name)
    
    def initialize_all(self) -> bool:
        """初始化所有服务
        
        Returns:
            bool: 初始化是否成功
        """
        # 启动前先校验关键配置，避免服务启动到一半才暴露缺少密钥或数据库配置。
        settings.validate_runtime_config()
        success = True
        for name in self._services:
            if not self.initialize_service(name):
                success = False
        return success
    
    async def initialize_all_async(self) -> bool:
        """异步初始化所有服务
        
        Returns:
            bool: 初始化是否成功
        """
        # 统一通过异步工具层把同步初始化流程放到线程中执行。
        return await AsyncExecutionHelper.run_blocking(self.initialize_all)
    
    def health_check_all(self) -> Dict[str, Dict]:
        """健康检查所有服务
        
        Returns:
            Dict[str, Dict]: 健康检查结果
        """
        results = {}
        for name, service in self._services.items():
            try:
                health = service.health_check()
                health["initialized"] = self.is_initialized(name)
                if health.get("status") == "error":
                    self._recent_error[name] = str(health.get("message", ""))
                results[name] = health
            except Exception as e:
                self._last_event[name] = "health_check_failed"
                self._recent_error[name] = str(e)
                results[name] = {"status": "error", "message": str(e)}
        return results

    def get_runtime_status(self) -> Dict[str, object]:
        """汇总 AI 引擎及各个服务的运行状态。

        这个方法专门给状态接口使用，避免路由层直接访问内部字段，
        同时统一生成适合前端和人工排障使用的状态结构。
        """
        health_results = self.health_check_all()
        services = []
        healthy_services = 0
        warning_services = 0
        error_services = 0
        initialized_services = 0
        degraded_services = []
        unavailable_services = []

        for name in self._services:
            health = health_results.get(name, {})
            status = str(health.get("status", "unknown"))
            message = str(health.get("message", ""))
            initialized = self.is_initialized(name)
            # 除了通用状态字段，其余健康检查结果都归入 details，供状态接口做排障展示。
            details = {
                key: value
                for key, value in health.items()
                if key not in {"status", "message", "initialized"}
            }

            if initialized:
                initialized_services += 1

            if status == "ok":
                healthy_services += 1
            elif status == "warning":
                warning_services += 1
                degraded_services.append(name)
            else:
                error_services += 1
                degraded_services.append(name)

            if not initialized or status == "error":
                unavailable_services.append(name)

            services.append(
                {
                    "name": name,
                    "initialized": initialized,
                    "status": status,
                    "message": message,
                    "dependencies": self.get_service_dependencies(name),
                    "details": details,
                    "last_event": self._last_event.get(name),
                    "recent_error": self._recent_error.get(name),
                }
            )

        total_services = len(self._services)
        if total_services == 0:
            overall_status = "unknown"
        elif error_services == 0 and warning_services == 0 and initialized_services == total_services:
            overall_status = "ok"
        elif initialized_services == 0 and error_services > 0:
            overall_status = "error"
        else:
            overall_status = "degraded"

        summary = self._build_runtime_summary(
            overall_status=overall_status,
            total_services=total_services,
            initialized_services=initialized_services,
            degraded_services=degraded_services,
            unavailable_services=unavailable_services,
        )

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "overall_status": overall_status,
            "total_services": total_services,
            "initialized_services": initialized_services,
            "healthy_services": healthy_services,
            "warning_services": warning_services,
            "error_services": error_services,
            "degraded_services": degraded_services,
            "unavailable_services": unavailable_services,
            "services": services,
        }

    def _build_runtime_summary(
        self,
        *,
        overall_status: str,
        total_services: int,
        initialized_services: int,
        degraded_services: List[str],
        unavailable_services: List[str],
    ) -> str:
        """生成适合前端展示的人话状态摘要。"""
        if total_services == 0:
            return "当前没有已注册服务。"

        if overall_status == "ok":
            return f"主服务可用，全部 {total_services} 个服务均已就绪。"

        if overall_status == "error":
            return "主服务异常，当前核心服务尚未准备完成。"

        parts = [f"主服务可用，但处于降级模式，已初始化 {initialized_services}/{total_services} 个服务"]
        if degraded_services:
            parts.append(f"异常或告警服务：{', '.join(degraded_services)}")
        if unavailable_services:
            parts.append(f"当前不可用：{', '.join(unavailable_services)}")
        return "；".join(parts) + "。"
    
    async def health_check_all_async(self) -> Dict[str, Dict]:
        """异步健康检查所有服务
        
        Returns:
            Dict[str, Dict]: 健康检查结果
        """
        results = {}
        for name, service in self._services.items():
            try:
                results[name] = await service.health_check_async()
            except Exception as e:
                results[name] = {"status": "error", "message": str(e)}
        return results
    
    def shutdown_all(self):
        """关闭所有服务
        
        调用所有服务的shutdown方法（如果存在）
        """
        # 关闭顺序与初始化顺序相反，尽量避免上层服务比底层依赖更晚释放。
        for name in reversed(self._init_order or list(self._services.keys())):
            service = self._services.get(name)
            if not service:
                continue
            try:
                service.shutdown()
                self._initialized[name] = False
                self._last_event[name] = "shutdown"
                self._logger.info(f"服务关闭成功: {name}")
            except Exception as e:
                self._last_event[name] = "shutdown_failed"
                self._recent_error[name] = str(e)
                self._logger.error(f"服务关闭异常: {name}, 错误: {str(e)}")
        self._init_order.clear()
    
    async def shutdown_all_async(self):
        """异步关闭所有服务
        
        调用所有服务的shutdown_async方法
        """
        for name, service in self._services.items():
            try:
                await service.shutdown_async()
                self._logger.info(f"服务异步关闭成功: {name}")
            except Exception as e:
                self._logger.error(f"服务异步关闭异常: {name}, 错误: {str(e)}")


# 创建全局服务管理器实例
service_manager = ServiceManager()
