# difficulty_service

`difficulty_service` 是 AI 引擎里负责题目难度评估的服务包，当前支持：

- `data_structure`
- `math`

这套结构的目标是把“服务编排、模型资源、特征提取、学科规则”拆开，避免所有逻辑都堆在一个文件里。

## 文件职责

### [`difficulty.py`](D:\a.Java\PAW-Patrol\ai-engine\services\difficulty_service\difficulty.py)

对外服务入口，负责：

- 暴露 `DifficultyRanker`
- 初始化服务和健康检查
- 调用 embedding 接口
- 组织整条预测流程
- 调用 `model_store` 和 `feature_extractor`
- 管理 embedding 缓存和短期结果缓存

### [`model_store.py`](D:\a.Java\PAW-Patrol\ai-engine\services\difficulty_service\model_store.py)

模型资源管理层，负责：

- 按学科定位模型文件路径
- 校验模型文件是否存在
- 加载 `model.json`
- 加载 `feature_keys.json`
- 加载 `encoding_mappings.json`
- 预构建 `feature_plan`
- 缓存已加载的学科模型资源

### [`feature_extractor.py`](D:\a.Java\PAW-Patrol\ai-engine\services\difficulty_service\feature_extractor.py)

特征提取层，负责：

- 统一构造题目完整文本
- 提取通用文本特征
- 提取选项特征
- 调用学科处理器补齐学科特征
- 执行学科编码
- 补齐训练阶段要求但预测时可能缺失的字段

### [`subject_handlers.py`](D:\a.Java\PAW-Patrol\ai-engine\services\difficulty_service\subject_handlers.py)

学科规则层，负责：

- 归一化学科名
- 归一化题型
- 数据结构学科规则
- 数学学科规则
- 注册学科处理器路由表

## 调用链

1. 路由层调用 `DifficultyRanker.arank_difficulty(...)`
2. `difficulty.py` 归一化学科并从 `model_store` 获取模型资源
3. `difficulty.py` 调用 `feature_extractor.extract(...)`
4. `feature_extractor.py` 调用 `subject_handlers.py` 补齐学科特征
5. `difficulty.py` 组装最终特征向量并调用 XGBoost 模型预测

## 当前设计原则

- 只有 `DifficultyRanker` 作为真正的服务类接入 `service_manager`
- `model_store`、`feature_extractor`、`subject_handlers` 都是内部组件，不单独注册服务
- 学科扩展优先通过新增处理器和配置完成，而不是继续在主服务里堆 `if/elif`
