import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV


BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "config" / "model_config.json"


def load_config():
    """加载 difficulty 训练配置。"""
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def merge_training_config(config, subject):
    """合并全局训练配置与学科特定训练配置。"""
    training_config = dict(config.get('training', {}))
    subject_training = config.get('subjects', {}).get(subject, {}).get('training', {})

    if 'param_grid' in training_config:
        training_config['param_grid'] = dict(training_config['param_grid'])

    for key, value in subject_training.items():
        if key == 'param_grid':
            merged_param_grid = dict(training_config.get('param_grid', {}))
            merged_param_grid.update(value)
            training_config['param_grid'] = merged_param_grid
        else:
            training_config[key] = value

    return training_config

def collect_feature_keys(data):
    """收集所有特征键"""
    feature_keys = set()
    for item in data:
        for key in item.keys():
            if key not in ['id', 'dok', 'question_text']:
                feature_keys.add(key)
    # 排序特征键，确保顺序一致
    return sorted(feature_keys)

def extract_features(data, embeddings, feature_keys):
    """提取特征和标签"""
    X = []
    y = []
    
    for i, item in enumerate(data):
        # 按照固定顺序提取特征
        features = []
        for key in feature_keys:
            # 处理缺失值
            value = item.get(key, None)
            if value is None:
                features.append(np.nan)
            else:
                # 确保所有特征都是数值类型
                try:
                    # 尝试转换为浮点数
                    features.append(float(value))
                except (ValueError, TypeError):
                    # 如果转换失败，使用0
                    features.append(0.0)
        
        # 添加向量
        features.extend(embeddings[i])
        
        X.append(features)
        # 将dok值从1-4调整为0-3
        y.append(item['dok'] - 1)
    
    # 转换为float32，适合GPU
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def main(subject):
    """主函数"""
    config = load_config()
    training_config = merge_training_config(config, subject)
    input_dir = BASE_DIR / 'data' / subject / 'processed'
    output_dir = BASE_DIR / 'models' / subject / 'xgboost'

    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取训练集和测试集
    with (input_dir / 'train_data.json').open('r', encoding='utf-8') as f:
        train_data = json.load(f)

    with (input_dir / 'test_data.json').open('r', encoding='utf-8') as f:
        test_data = json.load(f)

    # 读取向量
    train_embeddings = np.load(input_dir / 'train_embeddings.npy').astype(np.float32)
    test_embeddings = np.load(input_dir / 'test_embeddings.npy').astype(np.float32)

    # 收集特征键（从训练集）
    feature_keys = collect_feature_keys(train_data)
    print(f'特征数量: {len(feature_keys)}')
    print(f'特征键: {feature_keys[:10]}...')  # 显示前10个特征

    # 提取特征和标签
    X_train, y_train = extract_features(train_data, train_embeddings, feature_keys)
    X_test, y_test = extract_features(test_data, test_embeddings, feature_keys)

    print(f'训练集大小: {len(X_train)}, 特征维度: {X_train.shape[1]}')
    print(f'测试集大小: {len(X_test)}, 特征维度: {X_test.shape[1]}')

    # 不同学科允许配置不同的参数搜索空间；未配置时退回全局默认。
    default_n_estimators = training_config.get('n_estimators', 100)
    param_grid = training_config.get('param_grid') or {
        'max_depth': [training_config.get('max_depth', 6)],
        'learning_rate': [training_config.get('learning_rate', 0.1)],
        'n_estimators': [default_n_estimators],
        'subsample': [0.8],
        'colsample_bytree': [0.8]
    }

    xgb_device = training_config.get('xgb_device', 'cuda')
    xgb_tree_method = training_config.get('xgb_tree_method', 'hist')

    # 创建XGBoost分类器
    model = xgb.XGBClassifier(
        objective='multi:softmax',
        num_class=4,  # dok有4个等级（1-4）
        random_state=training_config.get('random_state', 42),
        tree_method=xgb_tree_method,
        device=xgb_device
    )

    # 使用网格搜索进行交叉验证调参
    print('开始交叉验证调参...')
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=training_config.get('cv', 3),
        scoring='accuracy',
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    # 输出最优参数
    print('最优参数:')
    print(grid_search.best_params_)
    print('最优交叉验证分数:', grid_search.best_score_)

    # 使用最优参数训练模型
    best_model = grid_search.best_estimator_

    # 预测
    y_pred = best_model.predict(X_test)
    # 将预测结果从0-3映射回1-4
    y_pred_original = y_pred + 1
    y_test_original = y_test + 1

    # 评估
    accuracy = accuracy_score(y_test, y_pred)
    print(f'测试集准确率: {accuracy:.4f}')
    print('分类报告:')
    print(classification_report(y_test_original, y_pred_original))

    # 保存模型，文件名与运行时配置保持一致。
    model_path = output_dir / 'model.json'
    best_model.save_model(model_path)
    print(f'模型已保存到{model_path}')

    # 保存特征键，用于后续预测
    # 包含向量部分的特征名
    full_feature_keys = feature_keys.copy()
    # 添加向量特征名
    vector_dim = train_embeddings.shape[1]
    for i in range(vector_dim):
        full_feature_keys.append(f'vector_{i}')

    with (output_dir / 'feature_keys.json').open('w', encoding='utf-8') as f:
        json.dump(full_feature_keys, f, ensure_ascii=False, indent=2)
    print(f'特征键已保存到{output_dir / "feature_keys.json"}')
    print(f'总特征数量: {len(full_feature_keys)} (手动特征: {len(feature_keys)}, 向量特征: {vector_dim})')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练XGBoost模型')
    parser.add_argument('subject', type=str, help='学科名称，如 data_structure 或 马克思')
    args = parser.parse_args()
    main(args.subject)
