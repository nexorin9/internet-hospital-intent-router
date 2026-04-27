"""
TF-IDF 意图分类器
基于 TF-IDF 向量化和朴素贝叶斯分类器实现患者意图识别
"""

import json
import os
import re
from typing import Tuple, List, Dict, Optional

import jieba
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np


# 默认置信度阈值配置
DEFAULT_CONFIDENCE_THRESHOLD = 0.6

# 全局配置缓存
_config_cache: Optional[Dict] = None


def get_config(config_path: Optional[str] = None) -> Dict:
    """
    获取配置文件内容

    Args:
        config_path: 配置文件路径，默认使用 config.yaml

    Returns:
        配置字典
    """
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    if config_path is None:
        # 查找项目根目录的 config.yaml
        current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(current_dir, "config.yaml")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            _config_cache = yaml.safe_load(f)
            return _config_cache
    except FileNotFoundError:
        # 配置文件不存在时返回默认配置
        return {
            "classification": {
                "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD
            },
            "llm": {
                "enabled": True,
                "fallback_threshold": DEFAULT_CONFIDENCE_THRESHOLD
            }
        }
    except yaml.YAMLError:
        return {
            "classification": {
                "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD
            },
            "llm": {
                "enabled": True,
                "fallback_threshold": DEFAULT_CONFIDENCE_THRESHOLD
            }
        }


def get_confidence_threshold() -> float:
    """
    获取置信度阈值

    优先级：环境变量 OVERRIDE_CONF_THRESHOLD > config.yaml > 默认值 0.6

    Returns:
        置信度阈值
    """
    # 优先读取环境变量
    env_threshold = os.getenv("OVERRIDE_CONF_THRESHOLD")
    if env_threshold:
        try:
            return float(env_threshold)
        except ValueError:
            pass

    # 读取配置文件
    config = get_config()
    threshold = config.get("classification", {}).get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
    return float(threshold)


def reload_config() -> Dict:
    """
    重新加载配置文件（清除缓存）

    Returns:
        新的配置字典
    """
    global _config_cache
    _config_cache = None
    return get_config()


class IntentClassifier:
    """互联网医院患者意图分类器"""

    def __init__(self, dataset_path: Optional[str] = None):
        """
        初始化分类器

        Args:
            dataset_path: 意图数据集路径，默认使用 data/intent_dataset.json
        """
        if dataset_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            dataset_path = os.path.join(base_dir, "data", "intent_dataset.json")

        self.dataset_path = dataset_path
        self.vectorizer = None
        self.classifier = None
        self.intents = []
        self._is_trained = False

    def _load_dataset(self) -> Tuple[List[str], List[str]]:
        """加载并解析数据集"""
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        texts = []
        labels = []

        for intent_data in data["intents"]:
            intent_name = intent_data["intent"]
            self.intents.append(intent_name)

            for sample in intent_data["samples"]:
                text = sample["text"]
                # 预处理：去除"语音："和"图片："前缀
                text = re.sub(r"^(语音|图片)：", "", text)
                texts.append(text)
                labels.append(intent_name)

        return texts, labels

    def _preprocess(self, text: str) -> str:
        """
        文本预处理

        Args:
            text: 原始文本

        Returns:
            分词后的文本
        """
        # 去除特殊前缀
        text = re.sub(r"^(语音|图片)：", "", text)
        # 使用 jieba 分词
        words = jieba.cut(text)
        # 过滤停用词和短词
        return " ".join(words)

    def train(self, test_size: float = 0.2, random_state: int = 42) -> Dict[str, float]:
        """
        训练分类器

        Args:
            test_size: 测试集比例
            random_state: 随机种子

        Returns:
            训练结果字典，包含准确率等指标
        """
        texts, labels = self._load_dataset()

        # 预处理文本
        processed_texts = [self._preprocess(text) for text in texts]

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            processed_texts, labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels
        )

        # TF-IDF 向量化
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95
        )

        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)

        # 训练朴素贝叶斯分类器
        self.classifier = MultinomialNB(alpha=0.1)
        self.classifier.fit(X_train_tfidf, y_train)

        # 评估
        y_pred = self.classifier.predict(X_test_tfidf)
        accuracy = accuracy_score(y_test, y_pred)

        self._is_trained = True

        results = {
            "accuracy": accuracy,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "num_features": len(self.vectorizer.vocabulary_),
            "intents": self.intents
        }

        # 如果测试集较大，添加详细报告
        if len(X_test) >= 10:
            results["classification_report"] = classification_report(
                y_test, y_pred, output_dict=True
            )

        return results

    def predict(self, text: str) -> Tuple[str, float]:
        """
        预测单个文本的意图

        Args:
            text: 输入文本

        Returns:
            (意图类别, 置信度) 元组
        """
        if not self._is_trained:
            raise ValueError("分类器未训练，请先调用 train() 方法")

        # 预处理
        processed_text = self._preprocess(text)
        text_tfidf = self.vectorizer.transform([processed_text])

        # 预测
        intent = self.classifier.predict(text_tfidf)[0]

        # 获取置信度
        confidence = self.get_confidence(text)

        return intent, confidence

    def get_confidence(self, text: str) -> float:
        """
        获取分类置信度

        Args:
            text: 输入文本

        Returns:
            置信度值 [0, 1]
        """
        if not self._is_trained:
            raise ValueError("分类器未训练，请先调用 train() 方法")

        # 预处理
        processed_text = self._preprocess(text)
        text_tfidf = self.vectorizer.transform([processed_text])

        # 获取概率分布
        proba = self.classifier.predict_proba(text_tfidf)[0]

        # 返回最高概率
        return float(max(proba))

    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """
        批量预测

        Args:
            texts: 输入文本列表

        Returns:
            [(意图, 置信度), ...] 列表
        """
        if not self._is_trained:
            raise ValueError("分类器未训练，请先调用 train() 方法")

        # 预处理
        processed_texts = [self._preprocess(text) for text in texts]
        texts_tfidf = self.vectorizer.transform(processed_texts)

        # 批量预测
        intents = self.classifier.predict(texts_tfidf)
        probas = self.classifier.predict_proba(texts_tfidf)
        confidences = [float(max(proba)) for proba in probas]

        return list(zip(intents, confidences))

    def get_all_intents(self) -> List[str]:
        """获取所有支持的意图类别"""
        return self.intents.copy()

    def save_model(self, model_path: str):
        """保存模型（序列化）"""
        import pickle

        model_data = {
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "intents": self.intents
        }

        with open(model_path, "wb") as f:
            pickle.dump(model_data, f)

    def load_model(self, model_path: str):
        """加载模型"""
        import pickle

        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        self.vectorizer = model_data["vectorizer"]
        self.classifier = model_data["classifier"]
        self.intents = model_data["intents"]
        self._is_trained = True


def main():
    """主函数：训练并测试分类器"""
    classifier = IntentClassifier()

    print("=" * 50)
    print("互联网医院意图分类器 - 训练与测试")
    print("=" * 50)

    # 训练
    print("\n[1] 训练模型...")
    results = classifier.train()

    print(f"    训练集大小: {results['train_size']}")
    print(f"    测试集大小: {results['test_size']}")
    print(f"    特征数量: {results['num_features']}")
    print(f"    准确率: {results['accuracy']:.2%}")
    print(f"    支持的意图: {', '.join(classifier.get_all_intents())}")

    # 打印详细报告
    if "classification_report" in results:
        print("\n[2] 分类报告:")
        report = results["classification_report"]
        for intent in classifier.get_all_intents():
            if intent in report:
                r = report[intent]
                print(f"    {intent}: 精确率={r['precision']:.2%}, 召回率={r['recall']:.2%}, F1={r['f1-score']:.2%}")

    # 测试预测
    print("\n[3] 测试预测:")
    test_cases = [
        "我想挂号",
        "请问怎么挂专家号",
        "这个药怎么吃",
        "帮我改一下预约时间",
        "检查报告出来了吗",
        "我要投诉",
        "医院几点开门"
    ]

    for text in test_cases:
        intent, confidence = classifier.predict(text)
        print(f"    文本: 「{text}」")
        print(f"    意图: {intent}, 置信度: {confidence:.2%}")
        print()


if __name__ == "__main__":
    main()
