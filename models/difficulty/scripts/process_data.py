import argparse
import json
import os
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

# 加载环境变量
app_env_path = Path(__file__).resolve().parents[3] / "config" / "app.env"
if app_env_path.exists():
    with open(app_env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                key, value = line.split('=', 1)
                os.environ[key] = value


BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "config" / "model_config.json"
EMBEDDING_API_PATH = "/api/v1/services/embeddings/text-embedding/text-embedding"


def load_config():
    """Load difficulty training config."""
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_subject_config(config, subject):
    """Read subject-specific config."""
    subject_config = config.get("subjects", {}).get(subject)
    if not subject_config:
        raise ValueError(f"配置文件中不存在学科配置: {subject}")
    return subject_config


def merge_training_config(config, subject):
    """Merge global and subject-specific training config."""
    training_config = dict(config.get("training", {}))
    subject_training = get_subject_config(config, subject).get("training", {})
    training_config.update(subject_training)
    return training_config


class BailianEmbeddingClient:
    """Minimal embedding client for offline difficulty data processing."""

    def __init__(self, config: dict):
        embedding_config = config["embedding"]
        api_key = embedding_config.get("api_key") or os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY，无法调用百炼 embedding")

        self.api_key = api_key
        self.base_url = embedding_config.get("base_url", "https://dashscope.aliyuncs.com").rstrip("/")
        self.model = embedding_config.get("model", "text-embedding-v4")
        self.dimension = int(embedding_config.get("dimension", 1024))
        self.batch_size = int(embedding_config.get("batch_size", 16))
        self.timeout_seconds = float(embedding_config.get("timeout_seconds", 30))
        self.max_retries = int(embedding_config.get("max_retries", 3))
        self.text_type = embedding_config.get("text_type", "document")
        self._client = httpx.Client(timeout=self.timeout_seconds)

    def close(self):
        self._client.close()

    def encode(self, texts, batch_size=None):
        """Encode texts with Bailian embedding API."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        actual_batch_size = batch_size or self.batch_size
        all_embeddings = []

        for start in range(0, len(texts), actual_batch_size):
            batch = texts[start : start + actual_batch_size]
            all_embeddings.extend(self._request_batch(batch))

        return np.array(all_embeddings, dtype=np.float32)

    def _request_batch(self, texts):
        payload = {
            "model": self.model,
            "input": {"texts": texts},
            "parameters": {
                "dimension": self.dimension,
                "text_type": self.text_type,
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        # 使用正确的百炼 embedding API 端点
        url = f"{self.base_url}{EMBEDDING_API_PATH}"

        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.post(url, json=payload, headers=headers)
                if response.status_code == 400:
                    # 打印详细的错误信息
                    print(f"400 Bad Request 响应: {response.text}")
                response.raise_for_status()
                body = response.json()
                embeddings = body.get("output", {}).get("embeddings")
                if not isinstance(embeddings, list):
                    raise ValueError(f"百炼 embedding 返回格式异常: {body}")
                return [item["embedding"] for item in embeddings]
            except Exception as error:
                last_error = error
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)

        raise RuntimeError(f"调用百炼 embedding 失败: {last_error}")


def build_embedding_model(config):
    """Build Bailian embedding client."""
    return BailianEmbeddingClient(config)


def enrich_question_text(item):
    """Append options and answer into question text for embedding."""
    question_text = item.get("question_text", "")

    options = item.get("options")
    if options:
        option_parts = [f"{key}: {value}" for key, value in options.items()]
        question_text += " 选项: " + " ".join(option_parts)

    answer = item.get("answer")
    if answer:
        question_text += f" 答案: {answer}"

    item["question_text"] = question_text
    item.pop("options", None)
    item.pop("answer", None)
    return question_text


def build_data_structure_context(train_data):
    """Build data structure encoding mappings."""
    all_types = sorted({item["type"] for item in train_data if item.get("type") is not None})
    all_expected_answer_types = sorted(
        {item["expected_answer_type"] for item in train_data if item.get("expected_answer_type") is not None}
    )
    topic_freq = Counter(item["topic"] for item in train_data if item.get("topic") is not None)

    return {
        "type_to_onehot": {value: index for index, value in enumerate(all_types)},
        "expected_answer_type_to_onehot": {
            value: index for index, value in enumerate(all_expected_answer_types)
        },
        "train_topic_freq": dict(topic_freq),
        "num_types": len(all_types),
        "num_expected_answer_types": len(all_expected_answer_types),
    }


def build_math_context(train_data):
    """Build math knowledge encoding mappings."""
    all_types = sorted({item["type"] for item in train_data if item.get("type") is not None})
    all_knowledge = sorted({knowledge for item in train_data for knowledge in item.get("knowledge") or []})

    return {
        "type_to_onehot": {value: index for index, value in enumerate(all_types)},
        "knowledge_to_onehot": {value: index for index, value in enumerate(all_knowledge)},
        "num_types": len(all_types),
        "num_knowledge": len(all_knowledge),
    }


def apply_type_onehot(item, type_to_onehot, num_types):
    """Convert question type to one-hot."""
    onehot = [0] * num_types
    type_value = item.pop("type", None)
    if type_value in type_to_onehot:
        onehot[type_to_onehot[type_value]] = 1

    for index, value in enumerate(onehot):
        item[f"type_onehot_{index}"] = value


def process_data_structure_item(raw_item, context):
    """Process data structure item features."""
    item = deepcopy(raw_item)
    enrich_question_text(item)

    apply_type_onehot(item, context["type_to_onehot"], context["num_types"])

    topic = item.pop("topic", None)
    item["topic_freq"] = context["train_topic_freq"].get(topic, 0)

    expected_answer_type = item.pop("expected_answer_type", None)
    expected_type_onehot = [0] * context["num_expected_answer_types"]
    expected_type_to_index = context["expected_answer_type_to_onehot"]
    if expected_answer_type in expected_type_to_index:
        expected_type_onehot[expected_type_to_index[expected_answer_type]] = 1

    for index, value in enumerate(expected_type_onehot):
        item[f"expected_answer_type_onehot_{index}"] = value

    return item


def process_math_item(raw_item, context):
    """Process math item features."""
    item = deepcopy(raw_item)
    enrich_question_text(item)

    apply_type_onehot(item, context["type_to_onehot"], context["num_types"])

    knowledge_list = item.pop("knowledge", None) or []
    knowledge_onehot = [0] * context["num_knowledge"]
    knowledge_to_index = context["knowledge_to_onehot"]
    for knowledge in knowledge_list:
        if knowledge in knowledge_to_index:
            knowledge_onehot[knowledge_to_index[knowledge]] = 1

    for index, value in enumerate(knowledge_onehot):
        item[f"knowledge_onehot_{index}"] = value
    item["knowledge_count"] = len(knowledge_list)

    return item


SUBJECT_PROCESSORS = {
    "data_structure": {
        "build_context": build_data_structure_context,
        "process_item": process_data_structure_item,
    },
    "math": {
        "build_context": build_math_context,
        "process_item": process_math_item,
    },
}


def resolve_subject_paths(config, subject):
    """Resolve input and output paths from config."""
    subject_config = get_subject_config(config, subject)
    subject_data = subject_config["data"]
    subject_model = subject_config["models"]["xgboost"]

    raw_dir = BASE_DIR / subject_data["raw_dir"]
    processed_dir = BASE_DIR / subject_data["processed_dir"]
    input_file = raw_dir / f"{subject}.json"
    model_output_dir = BASE_DIR / Path(subject_model["encoding_mappings_file"]).parent
    return input_file, processed_dir, model_output_dir


def process_dataset(dataset, process_item, context):
    """Convert dataset and collect text for embedding."""
    processed_data = []
    texts = []

    for raw_item in dataset:
        item = process_item(raw_item, context)
        processed_data.append(item)
        texts.append(item["question_text"])

    return processed_data, texts


def save_json(path, data):
    """Save JSON file."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def main(subject):
    """Process subject dataset and generate structured training artifacts."""
    if subject not in SUBJECT_PROCESSORS:
        supported_subjects = ", ".join(sorted(SUBJECT_PROCESSORS))
        raise ValueError(f"不支持的学科: {subject}。当前支持: {supported_subjects}")

    config = load_config()
    input_file, output_dir, model_output_dir = resolve_subject_paths(config, subject)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_output_dir.mkdir(parents=True, exist_ok=True)

    with input_file.open("r", encoding="utf-8") as file:
        data = json.load(file)

    training_config = merge_training_config(config, subject)
    test_size = training_config.get("test_size", 0.2)
    random_state = training_config.get("random_state", 42)

    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    dok_values = [item.get("dok", 0) for item in data]
    train_indices, test_indices = next(sss.split(data, dok_values))

    train_data = [data[index] for index in train_indices]
    test_data = [data[index] for index in test_indices]

    processor_config = SUBJECT_PROCESSORS[subject]
    context = processor_config["build_context"](train_data)
    process_item = processor_config["process_item"]

    train_data_processed, train_texts = process_dataset(train_data, process_item, context)
    test_data_processed, test_texts = process_dataset(test_data, process_item, context)

    print(f"开始为 {subject} 学科编码文本，共 {len(train_texts) + len(test_texts)} 条样本...")
    model = build_embedding_model(config)
    try:
        train_embeddings = model.encode(train_texts, batch_size=10)
        test_embeddings = model.encode(test_texts, batch_size=10)
    finally:
        model.close()
    print("文本编码完成")

    save_json(output_dir / "train_data.json", train_data_processed)
    save_json(output_dir / "test_data.json", test_data_processed)
    np.save(output_dir / "train_embeddings.npy", train_embeddings)
    np.save(output_dir / "test_embeddings.npy", test_embeddings)
    save_json(model_output_dir / "encoding_mappings.json", context)

    print(f"数据处理完成，结果已保存到 {output_dir}")
    print(f"编码映射已保存到 {model_output_dir / 'encoding_mappings.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理 difficulty 题库数据")
    parser.add_argument("subject", type=str, help="学科名称，如 data_structure 或 math")
    args = parser.parse_args()
    main(args.subject)
