"""
多模态输入模块单元测试

测试文字/语音/图片的标准化处理，验证 detect_modality() 正确识别输入类型。
"""

import sys
import os
import pytest

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from multi_modal_input import MultiModalInput, ModalityType, ProcessedInput


class TestMultiModalInput:
    """多模态输入处理器测试类"""

    @pytest.fixture
    def processor(self):
        """创建多模态输入处理器实例"""
        return MultiModalInput()

    # ==================== 文字输入测试 ====================

    def test_receive_text_basic(self, processor):
        """测试文字输入直接返回"""
        text = "我想挂内分泌科专家号"
        result = processor.receive_text(text)

        assert isinstance(result, ProcessedInput)
        assert result.modality == ModalityType.TEXT
        assert result.text == text
        assert result.confidence == 1.0
        assert result.is_mock is False
        assert result.original_input == text

    def test_receive_text_with_whitespace(self, processor):
        """测试文字输入首尾空白被去除"""
        text = "  我想挂内分泌科专家号  "
        result = processor.receive_text(text)

        assert result.text == "我想挂内分泌科专家号"
        assert result.metadata["original_length"] == len(text)
        assert result.metadata["clean_length"] == len("我想挂内分泌科专家号")

    def test_receive_text_empty(self, processor):
        """测试空文本输入"""
        result = processor.receive_text("")

        assert result.modality == ModalityType.TEXT
        assert result.text == ""
        assert result.confidence == 0.0
        assert "error" in result.metadata
        assert result.metadata["error"] == "空文本输入"

    def test_receive_text_none(self, processor):
        """测试 None 输入"""
        result = processor.receive_text(None)

        assert result.modality == ModalityType.TEXT
        assert result.text == ""
        assert result.confidence == 0.0
        assert "error" in result.metadata

    # ==================== 语音输入 Mock 测试 ====================

    def test_receive_voice_mock(self, processor):
        """测试语音输入 mock 识别"""
        # 使用已知存在于 mock_responses 中的哈希
        audio_data = "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5"
        result = processor.receive_voice(audio_data)

        assert isinstance(result, ProcessedInput)
        assert result.modality == ModalityType.VOICE
        assert result.is_mock is True
        assert "audio_hash" in result.metadata
        # 验证 mock 返回的是预定义的结果
        assert "挂号" in result.text or "mock" in result.text.lower()

    def test_receive_voice_mock_default(self, processor):
        """测试语音输入 mock 默认响应（未知哈希）"""
        # 使用随机字符串，应该返回默认 mock 结果
        audio_data = "some_random_audio_data_not_in_mock"
        result = processor.receive_voice(audio_data)

        assert result.modality == ModalityType.VOICE
        assert result.is_mock is True
        assert "mock" in result.text.lower() or "语音" in result.text

    def test_receive_voice_bytes(self, processor):
        """测试字节数据语音输入"""
        # MP3 文件头
        audio_bytes = b'\xff\xfb\x90\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
        result = processor.receive_voice(audio_bytes)

        assert result.modality == ModalityType.VOICE
        assert result.is_mock is True

    # ==================== 图片输入 Mock 测试 ====================

    def test_receive_image_mock(self, processor):
        """测试图片输入 mock OCR"""
        # 使用已知存在于 mock_responses 中的哈希
        image_data = "x1y2z3a4b5c6d7e8f9g0h1i2j3k4l5"
        result = processor.receive_image(image_data)

        assert isinstance(result, ProcessedInput)
        assert result.modality == ModalityType.IMAGE
        assert result.is_mock is True
        assert "image_hash" in result.metadata
        # 验证 mock 返回的是预定义的结果
        assert "图片" in result.text or "mock" in result.text.lower() or "挂号" in result.text

    def test_receive_image_mock_default(self, processor):
        """测试图片输入 mock 默认响应（未知哈希）"""
        # 使用随机字符串，应该返回默认 mock 结果
        image_data = "some_random_image_data_not_in_mock"
        result = processor.receive_image(image_data)

        assert result.modality == ModalityType.IMAGE
        assert result.is_mock is True
        assert "mock" in result.text.lower() or "图片" in result.text

    def test_receive_image_bytes(self, processor):
        """测试字节数据图片输入"""
        # PNG 文件头
        image_bytes = b'\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x00\x00\x00\x00\x00'
        result = processor.receive_image(image_bytes)

        assert result.modality == ModalityType.IMAGE
        assert result.is_mock is True

    # ==================== 模态检测测试 ====================

    def test_detect_modality_text_string(self, processor):
        """测试字符串文本检测"""
        result = processor.detect_modality("我想挂内分泌科专家号")
        assert result == ModalityType.TEXT

    def test_detect_modality_text_empty(self, processor):
        """测试空字符串检测"""
        result = processor.detect_modality("")
        assert result == ModalityType.UNKNOWN

    def test_detect_modality_text_whitespace_only(self, processor):
        """测试纯空白字符串检测"""
        result = processor.detect_modality("   ")
        assert result == ModalityType.UNKNOWN

    def test_detect_modality_none(self, processor):
        """测试 None 检测"""
        result = processor.detect_modality(None)
        assert result == ModalityType.UNKNOWN

    def test_detect_modality_audio_file_path(self, processor):
        """测试音频文件路径检测"""
        assert processor.detect_modality("/path/to/audio.wav") == ModalityType.VOICE
        assert processor.detect_modality("/path/to/audio.mp3") == ModalityType.VOICE
        assert processor.detect_modality("/path/to/audio.m4a") == ModalityType.VOICE
        assert processor.detect_modality("/path/to/audio.ogg") == ModalityType.VOICE
        assert processor.detect_modality("/path/to/audio.flac") == ModalityType.VOICE

    def test_detect_modality_image_file_path(self, processor):
        """测试图片文件路径检测"""
        assert processor.detect_modality("/path/to/image.jpg") == ModalityType.IMAGE
        assert processor.detect_modality("/path/to/image.jpeg") == ModalityType.IMAGE
        assert processor.detect_modality("/path/to/image.png") == ModalityType.IMAGE
        assert processor.detect_modality("/path/to/image.gif") == ModalityType.IMAGE
        assert processor.detect_modality("/path/to/image.bmp") == ModalityType.IMAGE
        assert processor.detect_modality("/path/to/image.webp") == ModalityType.IMAGE

    def test_detect_modality_voice_prefix(self, processor):
        """测试 voice: 前缀检测"""
        assert processor.detect_modality("voice:/path/to/audio.wav") == ModalityType.VOICE
        assert processor.detect_modality("audio:/path/to/audio.wav") == ModalityType.VOICE
        assert processor.detect_modality("voice:我想挂号") == ModalityType.VOICE

    def test_detect_modality_image_prefix(self, processor):
        """测试 image: 前缀检测"""
        assert processor.detect_modality("image:/path/to/image.jpg") == ModalityType.IMAGE
        assert processor.detect_modality("img:/path/to/image.jpg") == ModalityType.IMAGE
        assert processor.detect_modality("image:图片内容") == ModalityType.IMAGE

    def test_detect_modality_audio_bytes(self, processor):
        """测试音频字节检测"""
        # MP3
        assert processor.detect_modality(b'\xff\xfb\x90\x00\x00\x00\x00') == ModalityType.VOICE
        # WAV
        assert processor.detect_modality(b'RIFF\x00\x00\x00\x00WAVE') == ModalityType.VOICE
        # M4A
        assert processor.detect_modality(b'\x00\x00\x00\x18ftypm4a') == ModalityType.VOICE

    def test_detect_modality_image_bytes(self, processor):
        """测试图片字节检测"""
        # JPEG
        assert processor.detect_modality(b'\xff\xd8\xff\xe0\x00\x10JFIF') == ModalityType.IMAGE
        # PNG
        assert processor.detect_modality(b'\x89\x50\x4e\x47\x0d\x0a\x1a\x0a') == ModalityType.IMAGE
        # GIF
        assert processor.detect_modality(b'GIF89a\x01\x00\x01\x00') == ModalityType.IMAGE
        # BMP
        assert processor.detect_modality(b'BM\x00\x00\x00\x00') == ModalityType.IMAGE

    # ==================== 自动处理流程测试 ====================

    def test_process_text(self, processor):
        """测试自动处理文本输入"""
        result = processor.process("我想挂内分泌科专家号")
        assert result.modality == ModalityType.TEXT
        assert result.text == "我想挂内分泌科专家号"

    def test_process_voice(self, processor):
        """测试自动处理语音输入"""
        result = processor.process("voice:测试语音")
        assert result.modality == ModalityType.VOICE

    def test_process_image(self, processor):
        """测试自动处理图片输入"""
        result = processor.process("image:测试图片")
        assert result.modality == ModalityType.IMAGE

    def test_process_unknown(self, processor):
        """测试无法识别的输入"""
        # 使用无法识别的对象
        class UnknownObject:
            pass

        result = processor.process(UnknownObject())
        assert result.modality == ModalityType.UNKNOWN
        assert result.text == ""
        assert result.confidence == 0.0

    # ==================== ProcessedInput to_dict 测试 ====================

    def test_processed_input_to_dict(self, processor):
        """测试 ProcessedInput.to_dict() 方法"""
        result = processor.receive_text("测试文本")
        result_dict = result.to_dict()

        assert isinstance(result_dict, dict)
        assert "modality" in result_dict
        assert "text" in result_dict
        assert "confidence" in result_dict
        assert "metadata" in result_dict
        assert "is_mock" in result_dict
        assert result_dict["modality"] == "text"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
