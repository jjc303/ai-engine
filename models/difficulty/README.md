# 题目难度评级模型

本目录包含用于训练和使用题目难度评级模型的脚本和数据。

## 目录结构

```
difficulty/
├── config/
│   └── model_config.json          # 模型配置文件
├── data/
│   └── [subject]/               # 按学科分类的数据目录
│       ├── raw/                 # 原始数据
│       └── processed/            # 处理后的数据
├── models/
│   └── [subject]/               # 按学科分类的模型目录
│       └── [model_type]/        # 模型类型（xgboost、lightgbm等）
│           ├── model.json       # 训练好的模型
│           ├── feature_keys.json # 特征键列表
│           └── encoding_mappings.json # 推理阶段使用的编码映射
├── scripts/
│   ├── process_data.py          # 数据预处理脚本
│   ├── train_model.py           # 模型训练脚本
│   ├── evaluate_model.py        # 模型评估脚本
│   └── visualize_results.py    # 结果可视化脚本
└── outputs/
    └── [subject]/               # 按学科分类的输出目录
        └── visualizations/      # 可视化图表
```

## 学科目录示例

### 数据结构学科（data_structure）

```
difficulty/
├── data/
│   └── data_structure/
│       ├── raw/
│       │   └── data_structure.json
│       └── processed/
│           ├── test_data.json
│           ├── test_embeddings.npy
│           ├── train_data.json
│           └── train_embeddings.npy
├── models/
│   └── data_structure/
│       └── xgboost/
│           ├── model.json
│           ├── feature_keys.json
│           └── encoding_mappings.json
└── outputs/
    └── data_structure/
        └── visualizations/
            ├── feature_importance.png
            ├── feature_type_distribution.png
            ├── manual_feature_importance.png
            └── model_report.json
```

### 数学学科（math）

```
difficulty/
├── data/
│   └── math/
│       ├── raw/
│       │   └── math.json
│       └── processed/
│           ├── test_data.json
│           ├── test_embeddings.npy
│           ├── train_data.json
│           └── train_embeddings.npy
├── models/
│   └── math/
│       └── xgboost/
│           ├── model.json
│           ├── feature_keys.json
│           └── encoding_mappings.json
└── outputs/
    └── math/
        └── visualizations/
            ├── feature_importance.png
            ├── feature_type_distribution.png
            ├── manual_feature_importance.png
            └── model_report.json
```

## 使用说明

### 1. 数据预处理

```bash
python scripts/process_data.py data_structure
python scripts/process_data.py math
```

说明：
- `data_structure` 会提取 `topic`、`expected_answer_type` 等结构化特征
- `math` 会提取 `knowledge` 多标签特征，并生成对应的 one-hot 编码

### 2. 模型训练

```bash
python scripts/train_model.py data_structure
python scripts/train_model.py math
```

说明：
- 同一个训练脚本支持多学科
- 不同学科的模型产物会分别输出到 `models/<subject>/xgboost`

### 3. 模型评估

当前 `evaluate_model.py` 仍是独立实验脚本，建议后续再补齐与现有目录结构一致的参数和输入说明。

### 4. 结果可视化

```bash
python scripts/visualize_results.py data_structure
python scripts/visualize_results.py math
```

## 服务接入说明

`ai-engine` 的难度评级服务已支持按学科加载不同模型：

- 数据结构：`data_structure` / `数据结构`
- 数学：`math` / `数学` / `高等数学` / `高数`

请求示例：

```json
{
  "questions": [
    {
      "question_text": "极限 lim(x->0) sinx/x 的值是？",
      "type": "choice",
      "subject": "数学",
      "knowledge": ["limit", "trigonometric"]
    },
    {
      "question_text": "以下哪种数据结构是线性的？",
      "options": ["A. 树", "B. 图", "C. 栈", "D. 二叉树"],
      "answer": "C",
      "type": "choice",
      "subject": "数据结构"
    }
  ]
}
```

## 配置说明

模型配置文件位于 `config/model_config.json`，包含以下配置项：

- `model_name`: 模型名称
- `model_type`: 模型类型（xgboost、lightgbm、neural）
- `data`: 数据目录配置
- `models`: 模型文件配置
- `training`: 训练参数配置
- `embedding`: 嵌入模型配置

## 扩展说明

本目录结构设计支持多学科和多模型扩展：

### 添加新学科

在 `data/` 和 `models/` 下创建新的学科目录：

```
data/
├── data_structure/  # 数据结构学科
├── algorithm/      # 算法学科
├── database/       # 数据库学科
└── os/            # 操作系统学科

models/
├── data_structure/  # 数据结构学科模型
├── algorithm/      # 算法学科模型
├── database/       # 数据库学科模型
└── os/            # 操作系统学科模型
```

### 添加新模型类型

在学科目录下创建新的模型类型目录：

```
models/data_structure/
├── xgboost/         # XGBoost 模型
├── lightgbm/       # LightGBM 模型
└── neural/          # 神经网络模型
```

## 注意事项

1. 确保已安装依赖：`pip install -r requirements.txt`
2. 嵌入模型路径需要在 `config/model_config.json` 中正确配置
3. 数据格式应符合脚本要求的 JSON 格式
4. 训练数据应包含足够的样本以保证模型效果
5. 每个学科的模型和数据独立管理，避免混淆
