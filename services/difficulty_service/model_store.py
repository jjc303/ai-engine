"""difficulty 模型资源加载与缓存。"""

from __future__ import annotations

import json
from pathlib import Path

import xgboost as xgb

from utils.exceptions import DifficultyException
from utils.logger import get_logger


class DifficultyModelStore:
    """按学科管理难度模型、特征键和编码映射。"""

    def __init__(self, model_root: str | Path, logger=None):
        self._model_root = Path(model_root)
        self._logger = logger or get_logger(self.__class__.__name__)
        self._subject_models: dict[str, dict] = {}

    @property
    def subject_models(self) -> dict[str, dict]:
        return self._subject_models

    def get_loaded_subjects(self) -> list[str]:
        return sorted(self._subject_models.keys())

    def get_subject_model_paths(self, subject: str) -> dict[str, Path]:
        """返回指定学科的模型资源文件路径。"""
        subject_dir = self._model_root / "models" / subject / "xgboost"
        return {
            "model": subject_dir / "model.json",
            "feature_keys": subject_dir / "feature_keys.json",
            "encoding_mappings": subject_dir / "encoding_mappings.json",
        }

    def _validate_subject_files(self, subject: str, subject_paths: dict[str, Path]) -> None:
        """校验学科模型所需文件是否齐全。"""
        missing_files = [str(path) for path in subject_paths.values() if not path.exists()]
        if missing_files:
            raise DifficultyException(
                f"学科 {subject} 的难度模型文件不存在: {', '.join(missing_files)}"
            )

    def _load_model(self, model_path: Path):
        """加载单个学科的 XGBoost 模型。"""
        xgboost_model = xgb.XGBClassifier()
        xgboost_model.load_model(model_path)
        return xgboost_model

    @staticmethod
    def _load_json(json_path: Path):
        """读取 JSON 资源文件。"""
        with json_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def _build_feature_plan(feature_keys: list[str]) -> list[tuple[str, object]]:
        """把训练特征顺序预解析成预测期直接可用的执行计划。"""
        feature_plan = []
        for feature_key in feature_keys:
            if feature_key.startswith("vector_"):
                try:
                    feature_plan.append(("vector", int(feature_key.split("_")[1])))
                except (ValueError, IndexError):
                    feature_plan.append(("invalid_vector", feature_key))
            else:
                feature_plan.append(("scalar", feature_key))
        return feature_plan

    def _create_subject_resources(self, subject: str, subject_paths: dict[str, Path]) -> dict:
        """加载并组装单个学科的全部模型资源。"""
        self._logger.info(f"正在加载 {subject} 学科的难度模型...")
        xgboost_model = self._load_model(subject_paths["model"])
        feature_keys = self._load_json(subject_paths["feature_keys"])
        encoding_mappings = self._load_json(subject_paths["encoding_mappings"])
        # feature_plan 会把训练期的特征顺序预编译好，预测时就不用反复解析 vector_xxx。
        feature_plan = self._build_feature_plan(feature_keys)

        self._logger.info(f"{subject} 学科模型加载成功，共 {len(feature_keys)} 个特征")
        return {
            "model": xgboost_model,
            "feature_keys": feature_keys,
            "encoding_mappings": encoding_mappings,
            "feature_plan": feature_plan,
        }

    def ensure_subject_loaded(self, subject: str) -> dict:
        if subject in self._subject_models:
            return self._subject_models[subject]

        subject_paths = self.get_subject_model_paths(subject)
        self._validate_subject_files(subject, subject_paths)
        resources = self._create_subject_resources(subject, subject_paths)

        # 学科模型按需懒加载，避免服务启动时一次把所有学科资源都读进内存。
        self._subject_models[subject] = resources
        return resources

    def get_subject_resources(self, subject: str) -> dict:
        resources = self._subject_models.get(subject)
        if resources is None:
            raise DifficultyException(f"学科 {subject} 的难度模型尚未加载")
        return resources

    def clear(self) -> None:
        self._subject_models.clear()
