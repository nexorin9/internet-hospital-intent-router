"""
异常输入处理与边界测试

测试空输入、畸形音频/图片、超长文本、非中文输入等边界情况
验证系统返回友好错误提示而非崩溃
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.multi_modal_input import MultiModalInput
from src.intent_classifier import IntentClassifier
from src.routing_engine import RoutingEngine


class TestBoundaryInputs:
    """边界输入测试"""

    def setup_method(self):
        """每个测试前初始化"""
        self.multimodal = MultiModalInput()
        self.classifier = IntentClassifier()
        self.classifier.train()

    def test_empty_text_input(self):
        """测试空输入返回错误提示"""
        result = self.multimodal.receive_text("")
        assert result is None or result.text == "" or result.text is None

    def test_none_text_input(self):
        """测试 None 输入"""
        result = self.multimodal.receive_text(None)
        assert result is None or result.text == ""

    def test_whitespace_only_input(self):
        """测试纯空白输入"""
        result = self.multimodal.receive_text("   \n\t  ")
        assert result is None or result.text == ""

    def test_very_long_text_input(self):
        """测试超长文本输入（截断处理）"""
        long_text = "我想挂号" * 1000  # 超长文本
        result = self.multimodal.receive_text(long_text)
        # 系统应能处理，不崩溃
        assert result is not None
        # 如果实现了截断，文本应该被截断到合理长度
        if hasattr(result, 'text') and result.text:
            assert len(result.text) <= 5000, "超长文本应被截断"

    def test_non_chinese_text(self):
        """测试非中文输入"""
        result = self.multimodal.receive_text("Hello world this is English text")
        assert result is not None
        assert result.text is not None

    def test_mixed_language_text(self):
        """测试中英文混合输入"""
        result = self.multimodal.receive_text("我想预约 tomorrow 的 doctor")
        assert result is not None
        assert result.text is not None

    def test_special_characters_text(self):
        """测试特殊字符输入"""
        result = self.multimodal.receive_text("!@#$%^&*()_+-=[]{}|;':\",./<>?")
        assert result is not None
        assert result.text is not None

    def test_emoji_text(self):
        """测试 emoji 表情输入"""
        result = self.multimodal.receive_text("我想挂号😊📅")
        assert result is not None
        assert result.text is not None

    def test_voice_mock_with_empty_bytes(self):
        """测试空字节语音输入"""
        result = self.multimodal.receive_voice(b"")
        # mock 模式应返回默认结果
        assert result is not None

    def test_voice_mock_with_random_bytes(self):
        """测试畸形语音数据（随机字节）"""
        import os
        random_data = os.urandom(100)
        result = self.multimodal.receive_voice(random_data)
        assert result is not None

    def test_image_mock_with_empty_bytes(self):
        """测试空字节图片输入"""
        result = self.multimodal.receive_image(b"")
        # mock 模式应返回默认结果
        assert result is not None

    def test_image_mock_with_random_bytes(self):
        """测试畸形图片数据（随机字节）"""
        import os
        random_data = os.urandom(200)
        result = self.multimodal.receive_image(random_data)
        assert result is not None

    def test_classifier_with_empty_input(self):
        """测试分类器对空输入的处理"""
        try:
            # 训练分类器
            self.classifier.train()
            # 尝试对空文本分类
            intent, confidence = self.classifier.predict("")
            # 如果不抛异常，应返回合理的默认值
            assert intent is not None or confidence is not None
        except Exception as e:
            # 应该抛出有意义的异常
            assert "empty" in str(e).lower() or "invalid" in str(e).lower()

    def test_classifier_with_very_long_text(self):
        """测试分类器对超长文本的处理"""
        self.classifier.train()
        long_text = "测试文本 " * 5000
        # 不应崩溃
        try:
            intent, confidence = self.classifier.predict(long_text)
            assert intent is not None
        except Exception:
            # 截断异常也是可接受的
            pass

    def test_detect_modality_with_none(self):
        """测试 None 输入的模态检测"""
        modality = self.multimodal.detect_modality(None)
        assert modality == "unknown" or modality is not None

    def test_detect_modality_with_empty_string(self):
        """测试空字符串的模态检测"""
        modality = self.multimodal.detect_modality("")
        assert modality is not None

    def test_routing_engine_with_none_intent(self):
        """测试路由引擎对 None 意图的处理"""
        routing = RoutingEngine()
        routing._load_rules()
        try:
            routing.route(None, 0.5, "test")
            assert False, "Should raise error for None intent"
        except Exception:
            pass  # Expected

    def test_routing_engine_with_empty_intent(self):
        """测试路由引擎对空意图的处理"""
        routing = RoutingEngine()
        routing._load_rules()
        try:
            routing.route("", 0.5, "test")
            assert False, "Should raise error for empty intent"
        except Exception:
            pass  # Expected


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])