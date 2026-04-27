"""
单元测试：意图分类器
测试 TF-IDF 分类器在各类意图上的准确率，验证置信度输出格式正确
"""

import os
import sys
import json
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

# 确保 src 目录在 Python 路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from intent_classifier import IntentClassifier


class TestIntentClassifier:
    """意图分类器测试类"""

    @pytest.fixture
    def classifier(self):
        """创建并训练分类器 fixture"""
        clf = IntentClassifier()
        results = clf.train()
        return clf, results

    @pytest.fixture
    def dataset_path(self):
        """获取数据集路径"""
        base_dir = os.path.join(os.path.dirname(__file__), "..")
        return os.path.join(base_dir, "data", "intent_dataset.json")

    def test_train_executes_successfully(self, classifier):
        """测试 train() 能正常执行"""
        clf, results = classifier
        assert results is not None
        assert "accuracy" in results
        assert "train_size" in results
        assert "test_size" in results
        assert "num_features" in results
        assert "intents" in results

    def test_predict_returns_correct_format(self, classifier):
        """测试 predict() 返回正确格式"""
        clf, _ = classifier
        intent, confidence = clf.predict("我想挂号")

        assert isinstance(intent, str)
        assert intent in clf.get_all_intents()
        assert isinstance(confidence, (float, np.floating))
        assert 0 <= confidence <= 1

    def test_get_confidence_returns_valid_range(self, classifier):
        """测试 get_confidence() 返回 [0,1] 区间"""
        clf, _ = classifier

        test_texts = [
            "我想挂号",
            "请问这个药怎么吃",
            "帮我改一下预约时间",
            "检查报告出来了吗",
            "我要投诉",
            "医院几点开门"
        ]

        for text in test_texts:
            confidence = clf.get_confidence(text)
            assert isinstance(confidence, (float, np.floating)), f"置信度类型错误: {type(confidence)}"
            assert 0 <= confidence <= 1, f"置信度超出范围 [{text}]: {confidence}"

    def test_intent_classification_accuracy(self, classifier):
        """测试各类意图的分类准确率（≥70%）"""
        clf, results = classifier

        # 加载数据集获取测试样本
        dataset_path = os.path.join(
            os.path.dirname(__file__), "..", "data", "intent_dataset.json"
        )
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 每类意图取 5 个样本测试
        correct_counts = {intent: 0 for intent in clf.get_all_intents()}
        total_counts = {intent: 0 for intent in clf.get_all_intents()}

        for intent_data in data["intents"]:
            intent_name = intent_data["intent"]

            for sample in intent_data["samples"][:5]:
                text = sample["text"]
                # 去除语音/图片前缀（与 _load_dataset 保持一致）
                import re
                text = re.sub(r"^(语音|图片)：", "", text)

                predicted_intent, confidence = clf.predict(text)
                total_counts[intent_name] += 1
                if predicted_intent == intent_name:
                    correct_counts[intent_name] += 1

        # 计算每类准确率
        print("\n各类意图分类准确率:")
        for intent_name in clf.get_all_intents():
            if total_counts[intent_name] > 0:
                accuracy = correct_counts[intent_name] / total_counts[intent_name]
                print(f"  {intent_name}: {accuracy:.2%} ({correct_counts[intent_name]}/{total_counts[intent_name]})")
                assert accuracy >= 0.7, f"意图 '{intent_name}' 准确率 {accuracy:.2%} 低于 70%"

    def test_batch_predict(self, classifier):
        """测试批量预测接口"""
        clf, _ = classifier

        texts = [
            "我想挂号",
            "请问这个药怎么吃",
            "帮我改一下预约时间"
        ]

        results = clf.predict_batch(texts)

        assert len(results) == len(texts)
        for intent, confidence in results:
            assert isinstance(intent, str)
            assert intent in clf.get_all_intents()
            assert isinstance(confidence, (float, np.floating))
            assert 0 <= confidence <= 1

    def test_get_all_intents(self, classifier):
        """测试获取所有意图类别"""
        clf, _ = classifier
        intents = clf.get_all_intents()

        assert isinstance(intents, list)
        assert len(intents) == 6
        expected_intents = ["挂号", "咨询", "改预约", "查报告", "投诉", "其他"]
        for intent in expected_intents:
            assert intent in intents

    def test_confidence_sum_to_one(self, classifier):
        """测试置信度分布总和为1"""
        clf, _ = classifier

        text = "我想挂号专家号"
        processed_text = clf._preprocess(text)
        text_tfidf = clf.vectorizer.transform([processed_text])
        proba = clf.classifier.predict_proba(text_tfidf)[0]

        assert abs(sum(proba) - 1.0) < 1e-6, f"概率总和应等于1，实际为 {sum(proba)}"

    def test_unseen_text_classification(self, classifier):
        """测试未见过的文本分类"""
        clf, _ = classifier

        # 这些文本在训练集中不存在
        unseen_texts = [
            "帮我预约心内科",
            "这个药需要饭前吃还是饭后吃",
            "把我的门诊改到明天下午"
        ]

        for text in unseen_texts:
            intent, confidence = clf.predict(text)
            assert intent in clf.get_all_intents()
            assert 0 <= confidence <= 1

    def test_voice_prefix_handling(self, classifier):
        """测试语音前缀 '语音：' 的处理"""
        clf, _ = classifier

        text_with_prefix = "语音：我想挂号"
        text_without_prefix = "我想挂号"

        intent_with, conf_with = clf.predict(text_with_prefix)
        intent_without, conf_without = clf.predict(text_without_prefix)

        # 两者应该得到相同意图
        assert intent_with == intent_without
        # 置信度也应该相同
        assert abs(conf_with - conf_without) < 0.01

    def test_image_prefix_handling(self, classifier):
        """测试图片前缀 '图片：' 的处理"""
        clf, _ = classifier

        text_with_prefix = "图片：预约单截图"
        text_without_prefix = "预约单截图"

        intent_with, conf_with = clf.predict(text_with_prefix)
        intent_without, conf_without = clf.predict(text_without_prefix)

        # 两者应该得到相同意图
        assert intent_with == intent_without


class TestIntentClassifierUntrained:
    """未训练分类器的异常处理测试"""

    def test_predict_without_training_raises_error(self):
        """测试未训练时调用 predict 抛出异常"""
        clf = IntentClassifier()
        with pytest.raises(ValueError, match="未训练"):
            clf.predict("我想挂号")

    def test_get_confidence_without_training_raises_error(self):
        """测试未训练时调用 get_confidence 抛出异常"""
        clf = IntentClassifier()
        with pytest.raises(ValueError, match="未训练"):
            clf.get_confidence("我想挂号")

    def test_predict_batch_without_training_raises_error(self):
        """测试未训练时调用 predict_batch 抛出异常"""
        clf = IntentClassifier()
        with pytest.raises(ValueError, match="未训练"):
            clf.predict_batch(["我想挂号"])


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])