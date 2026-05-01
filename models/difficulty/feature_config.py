"""难度评估服务的静态特征配置。

这些规则主要用于特征工程阶段，帮助模型从题面中提取
概念密度、操作复杂度、条件限制和结构信号。
它们属于模型侧静态资源，因此单独放在 difficulty 模型目录维护。
"""

# 题面中常见的专业术语，用于估计概念密度和知识点复杂度。
DIFFICULTY_TECHNICAL_TERMS = [
    "数据结构",
    "算法",
    "时间复杂度",
    "空间复杂度",
    "栈",
    "队列",
    "链表",
    "树",
    "图",
    "排序",
    "查找",
    "哈希",
    "递归",
    "迭代",
]

# 动作词通常对应操作要求，能辅助判断题目所需的推理和实现步骤。
DIFFICULTY_ACTION_VERBS = [
    "计算",
    "分析",
    "设计",
    "实现",
    "优化",
    "判断",
    "比较",
    "排序",
    "查找",
    "插入",
    "删除",
    "遍历",
]

DIFFICULTY_NEGATIVE_WORDS = ["不", "非", "没有", "不是", "无"]

DIFFICULTY_QUESTION_WORDS = ["什么", "如何", "为什么", "哪个", "哪些", "怎样", "吗", "呢"]

DIFFICULTY_COMPARE_WORDS = [
    "比较",
    "区别",
    "相同",
    "不同",
    "大于",
    "小于",
    "等于",
    "优于",
    "劣于",
]

DIFFICULTY_CONDITION_WORDS = ["如果", "若", "当", "在", "情况下", "假设", "条件"]

DIFFICULTY_CALC_WORDS = ["计算", "求", "算", "推导", "证明"]

DIFFICULTY_MULTI_STEP_WORDS = ["然后", "接着", "之后", "最后", "首先", "其次", "再次"]

DIFFICULTY_KEYWORDS = [
    "复杂度",
    "效率",
    "最优",
    "最坏",
    "平均",
    "时间",
    "空间",
    "存储",
    "访问",
    "遍历",
]

# 代码和数学表达式的正则特征，供特征工程阶段快速提取结构信号。
DIFFICULTY_CODE_PATTERNS = [
    r"```[\s\S]*?```",
    r"`[^`]+`",
    r"\b(for|while|if|else|return|def|class|function)\b",
]

DIFFICULTY_MATH_PATTERNS = [
    r"\$[^$]+\$",
    r"\\[a-zA-Z]+\{[^}]*\}",
    r"\b[a-zA-Z]\s*=\s*[^,;\n]+",
]

# 不同前端或数据源可能传不同写法，这里统一成训练时使用的学科标识。
DIFFICULTY_SUBJECT_ALIASES = {
    "data_structure": "data_structure",
    "数据结构": "data_structure",
    "data-structure": "data_structure",
    "math": "math",
    "数学": "math",
    "高等数学": "math",
    "高数": "math",
}

# 数据结构学科的题型别名映射。
DIFFICULTY_DATA_STRUCTURE_TYPE_ALIASES = {
    "choice": "choice",
    "single": "choice",
    "single_choice": "choice",
    "multiple_choice": "choice",
    "填空题": "fill",
    "fill": "fill",
    "判断题": "judge",
    "judge": "judge",
    "true_false": "judge",
    "简答题": "short_answer",
    "short_answer": "short_answer",
    "essay": "short_answer",
}

# 数学学科的题型别名映射。
DIFFICULTY_MATH_TYPE_ALIASES = {
    "choice": "choice",
    "single": "choice",
    "single_choice": "choice",
    "选择题": "choice",
    "fill": "fill",
    "填空题": "fill",
    "essay": "essay",
    "简答题": "essay",
    "证明题": "essay",
}

# 题面关键词到数学知识点的弱映射，用于线上预测阶段补齐缺失标签。
DIFFICULTY_MATH_KNOWLEDGE_HINTS = {
    "limit": ["极限", "lim", "无穷小", "趋于"],
    "trigonometric": ["sin", "cos", "tan", "三角"],
    "derivative": ["导数", "f'(", "求导", "微分"],
    "definition": ["定义", "按定义"],
    "integral": ["积分", "\\int", "∫"],
    "definite": ["定积分", "\\int_", "上下限"],
    "lhospital": ["洛必达", "l'hospital", "罗必达"],
    "taylor": ["泰勒", "taylor", "展开式"],
    "equivalent": ["等价无穷小", "等价替换"],
    "implicit": ["隐函数", "隐式"],
    "improper": ["反常积分", "广义积分"],
    "line_integral": ["曲线积分"],
    "double": ["二重积分"],
    "gradient": ["梯度"],
    "optimization": ["最值", "极值", "优化"],
    "application": ["应用题", "实际问题"],
    "geometry": ["几何", "图形", "面积", "体积"],
    "vector": ["向量", "点积", "叉积"],
    "piecewise": ["分段函数"],
    "abs_piecewise": ["绝对值", "|x|"],
}

# 数学学科布尔结构特征的提示词映射。
DIFFICULTY_MATH_BOOLEAN_FEATURE_HINTS = {
    "requires_lhospital": ["洛必达", "l'hospital", "罗必达"],
    "requires_taylor": ["泰勒", "taylor"],
    "requires_equivalent": ["等价无穷小", "等价替换"],
    "has_parameter": ["参数", "a>", "a<", "λ", "k"],
    "needs_discussion": ["讨论", "分类", "分情况"],
    "is_application": ["应用题", "实际问题", "生产", "工程"],
    "has_improper": ["反常积分", "广义积分"],
    "has_piecewise": ["分段函数"],
    "has_abs": ["绝对值", "|x|"],
    "requires_definite_prop": ["定积分性质", "奇偶性", "周期性"],
    "requires_exchange_order": ["交换积分次序", "换序"],
    "requires_line_surface": ["曲线积分", "曲面积分"],
    "has_complex": ["复数"],
    "has_vector": ["向量", "点积", "叉积"],
    "has_geometry": ["几何", "图形", "面积", "体积"],
    "needs_proof": ["证明"],
    "needs_graph": ["图像", "作图", "画出"],
}

# 用于估计数学题步骤复杂度的提示词。
DIFFICULTY_MATH_CALC_STEP_MARKERS = ["然后", "再", "最后", "先", "求", "证明", "计算", "化简"]

# 用于估计抽象层级的提示词。
DIFFICULTY_MATH_ABSTRACT_CORE_WORDS = ["证明", "讨论", "推导"]
DIFFICULTY_MATH_ABSTRACT_HIGHER_WORDS = ["抽象", "一般情况", "任意"]

# 用于估计陈述确定性的词表。
DIFFICULTY_CERTAINTY_WORDS = ["必须", "一定", "总是", "显然", "必然"]
DIFFICULTY_UNCERTAINTY_WORDS = ["可能", "也许", "或许", "大概", "不一定"]
