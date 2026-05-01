import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb


BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "config" / "model_config.json"


def load_config():
    """加载 difficulty 可视化配置。"""
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_subject_config(config, subject):
    """读取学科级配置。"""
    subject_config = config.get("subjects", {}).get(subject)
    if not subject_config:
        raise ValueError(f"配置文件中不存在学科配置：{subject}")
    return subject_config


def resolve_subject_paths(config, subject):
    """根据学科配置解析模型目录和可视化输出目录。"""
    subject_config = get_subject_config(config, subject)
    model_config = subject_config["models"]["xgboost"]
    output_config = subject_config["outputs"]

    model_path = BASE_DIR / model_config["model_file"]
    feature_keys_path = BASE_DIR / model_config["feature_keys_file"]
    output_dir = BASE_DIR / output_config["visualizations_dir"]
    return model_path, feature_keys_path, output_dir


def get_model_tree_count(model):
    """尽量稳定地获取树数量，避免某些版本加载后 n_estimators 为空。"""
    if getattr(model, "n_estimators", None):
        return model.n_estimators
    booster = model.get_booster()
    return len(booster.get_dump())

def visualize_model(subject):
    """可视化XGBoost模型结果"""
    config = load_config()
    model_path, feature_keys_path, output_dir = resolve_subject_paths(config, subject)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    
    # 加载特征键
    with feature_keys_path.open('r', encoding='utf-8') as f:
        feature_keys = json.load(f)
    
    print(f"\n{'='*60}")
    print(f"模型可视化报告 - {subject}")
    print(f"{'='*60}")
    
    # 1. 模型基本信息
    print(f"\n【模型基本信息】")
    print(f"  - 模型类型: XGBoost分类器")
    print(f"  - 目标类别数: 4 (DOK 1-4)")
    print(f"  - 总特征数: {len(feature_keys)}")
    print(f"  - 树的数量: {get_model_tree_count(model)}")
    
    # 2. 特征重要性
    print(f"\n【特征重要性 (Top 20)】")
    importance = model.feature_importances_
    feature_importance = list(zip(feature_keys, importance))
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    for i, (feature, score) in enumerate(feature_importance[:20], 1):
        print(f"  {i:2d}. {feature:40s} {score:.4f}")
    
    # 3. 手动特征 vs 向量特征重要性对比
    manual_features = [f for f in feature_keys if not f.startswith('vector_')]
    vector_features = [f for f in feature_keys if f.startswith('vector_')]
    
    manual_importance = sum(importance[feature_keys.index(f)] for f in manual_features)
    vector_importance = sum(importance[feature_keys.index(f)] for f in vector_features)
    
    print(f"\n【特征类型重要性对比】")
    print(f"  - 手动特征 ({len(manual_features)}个): {manual_importance:.4f}")
    print(f"  - 向量特征 ({len(vector_features)}个): {vector_importance:.4f}")
    
    # 图1: Top 15特征重要性柱状图
    plt.figure(figsize=(12, 8))
    top_features = feature_importance[:15]
    features, scores = zip(*top_features)
    plt.barh(range(len(features)), scores, align='center')
    plt.yticks(range(len(features)), features)
    plt.xlabel('Importance Score')
    plt.title(f'Top 15 Feature Importance - {subject}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n  ✓ 特征重要性图已保存: {output_dir / 'feature_importance.png'}")
    
    # 图2: 特征类型饼图
    plt.figure(figsize=(8, 8))
    labels = ['Manual Features', 'Vector Features']
    sizes = [manual_importance, vector_importance]
    colors = ['#ff9999', '#66b3ff']
    explode = (0.05, 0)
    plt.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
            shadow=True, startangle=90)
    plt.title(f'Feature Type Importance Distribution - {subject}')
    plt.axis('equal')
    plt.savefig(output_dir / 'feature_type_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 特征类型分布图已保存: {output_dir / 'feature_type_distribution.png'}")
    
    # 图3: 手动特征重要性（排除向量特征）
    manual_feature_importance = [(f, importance[feature_keys.index(f)]) 
                                  for f in manual_features]
    manual_feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    if manual_feature_importance:
        plt.figure(figsize=(12, max(6, len(manual_feature_importance) * 0.3)))
        features, scores = zip(*manual_feature_importance)
        plt.barh(range(len(features)), scores, align='center', color='coral')
        plt.yticks(range(len(features)), features, fontsize=8)
        plt.xlabel('Importance Score')
        plt.title(f'Manual Feature Importance - {subject}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(output_dir / 'manual_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 手动特征重要性图已保存: {output_dir / 'manual_feature_importance.png'}")
    
    # 5. 保存详细报告
    report = {
        'model_info': {
            'subject': subject,
            'n_estimators': get_model_tree_count(model),
            'n_features': len(feature_keys),
            'n_manual_features': len(manual_features),
            'n_vector_features': len(vector_features)
        },
        'feature_importance': {
            'top_20': [{'feature': f, 'importance': float(s)} for f, s in feature_importance[:20]],
            'manual_vs_vector': {
                'manual_importance': float(manual_importance),
                'vector_importance': float(vector_importance)
            }
        }
    }
    
    with (output_dir / 'model_report.json').open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 详细报告已保存: {output_dir / 'model_report.json'}")
    
    print(f"\n{'='*60}")
    print("可视化完成！")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='可视化XGBoost模型')
    parser.add_argument('subject', type=str, help='学科名称，如 data_structure 或 马克思')
    args = parser.parse_args()
    visualize_model(args.subject)
