"""
多模态输入接收模块

支持文字、语音、图片三种输入模态的接收与标准化处理。
语音和图片识别采用 mock 实现，可配置 API key 切换到真实服务。
"""

import json
import os
import re
import hashlib
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum

# 尝试导入 dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class ModalityType(Enum):
    """输入模态类型"""
    TEXT = "text"
    VOICE = "voice"
    IMAGE = "image"
    UNKNOWN = "unknown"


@dataclass
class ProcessedInput:
    """标准化后的输入"""
    original_input: Any          # 原始输入
    modality: ModalityType       # 输入模态
    text: str                    # 标准化后的文本
    confidence: float            # 识别置信度
    metadata: Dict[str, Any]     # 元数据信息
    is_mock: bool                # 是否为 mock 识别结果

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": self.modality.value,
            "text": self.text,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "is_mock": self.is_mock
        }


class MultiModalInput:
    """多模态输入处理器"""

    # 支持的音频格式
    SUPPORTED_AUDIO_FORMATS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
    # 支持的图片格式
    SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

    def __init__(self, mock_responses_path: Optional[str] = None):
        """
        初始化多模态输入处理器

        Args:
            mock_responses_path: mock 响应数据文件路径
        """
        if mock_responses_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            mock_responses_path = os.path.join(base_dir, "data", "mock_responses.json")

        self.mock_responses_path = mock_responses_path
        self.mock_responses: Dict[str, Any] = {}
        self._load_mock_responses()

        # API key 配置（用于切换到真实服务）
        self.speech_api_key = os.getenv("SPEECH_API_KEY")
        self.ocr_api_key = os.getenv("OCR_API_KEY")

    def _load_mock_responses(self) -> None:
        """加载 mock 响应数据"""
        try:
            if os.path.exists(self.mock_responses_path):
                with open(self.mock_responses_path, "r", encoding="utf-8") as f:
                    self.mock_responses = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"警告: 无法加载 mock 响应文件 ({self.mock_responses_path}): {e}")
            self.mock_responses = {}

    def _get_mock_voice_response(self, audio_hash: str) -> Tuple[str, float]:
        """
        获取 mock 语音识别结果

        Args:
            audio_hash: 音频内容的哈希值

        Returns:
            (识别文本, 置信度)
        """
        # 尝试直接匹配哈希
        if "voice_responses" in self.mock_responses:
            responses = self.mock_responses["voice_responses"]
            if audio_hash in responses:
                return responses[audio_hash]["text"], responses[audio_hash].get("confidence", 0.9)

        # 尝试基于哈希的前缀匹配（取前8位）
        short_hash = audio_hash[:8]
        for key, value in self.mock_responses.get("voice_responses", {}).items():
            if key.startswith(short_hash):
                return value["text"], value.get("confidence", 0.9)

        # 返回默认 mock 结果
        return "语音识别结果（mock模式）", 0.85

    def _get_mock_image_response(self, image_hash: str) -> Tuple[str, float]:
        """
        获取 mock 图片 OCR 结果

        Args:
            image_hash: 图片内容的哈希值

        Returns:
            (图片描述文本, 置信度)
        """
        # 尝试直接匹配哈希
        if "image_responses" in self.mock_responses:
            responses = self.mock_responses["image_responses"]
            if image_hash in responses:
                return responses[image_hash]["text"], responses[image_hash].get("confidence", 0.9)

        # 尝试基于哈希的前缀匹配
        short_hash = image_hash[:8]
        for key, value in self.mock_responses.get("image_responses", {}).items():
            if key.startswith(short_hash):
                return value["text"], value.get("confidence", 0.9)

        # 返回默认 mock 结果
        return "图片内容描述（mock模式）", 0.8

    def detect_modality(self, input_data: Any) -> ModalityType:
        """
        自动检测输入模态类型

        Args:
            input_data: 输入数据，可以是字符串、字节数据或文件对象

        Returns:
            ModalityType: 检测到的模态类型
        """
        if input_data is None:
            return ModalityType.UNKNOWN

        # 如果是字符串，判断是否为文件路径
        if isinstance(input_data, str):
            # 去除首尾空白
            input_data = input_data.strip()

            if not input_data:
                return ModalityType.UNKNOWN

            # 检查是否为文件路径
            lower_path = input_data.lower()
            for ext in self.SUPPORTED_AUDIO_FORMATS:
                if lower_path.endswith(ext):
                    return ModalityType.VOICE
            for ext in self.SUPPORTED_IMAGE_FORMATS:
                if lower_path.endswith(ext):
                    return ModalityType.IMAGE

            # 检查是否包含特殊前缀标记
            if "voice:" in lower_path or "audio:" in lower_path:
                return ModalityType.VOICE
            if "image:" in lower_path or "img:" in lower_path:
                return ModalityType.IMAGE

            # 纯文本
            return ModalityType.TEXT

        # 如果是字节数据，尝试检测类型
        if isinstance(input_data, (bytes, bytearray)):
            # 检查文件头
            if self._is_audio_bytes(input_data):
                return ModalityType.VOICE
            if self._is_image_bytes(input_data):
                return ModalityType.IMAGE
            return ModalityType.UNKNOWN

        # 如果是文件对象
        if hasattr(input_data, 'read'):
            # 尝试读取文件头
            header = input_data.read(16)
            input_data.seek(0)  # 恢复指针
            if self._is_audio_bytes(header):
                return ModalityType.VOICE
            if self._is_image_bytes(header):
                return ModalityType.IMAGE
            return ModalityType.UNKNOWN

        return ModalityType.UNKNOWN

    def _is_audio_bytes(self, data: bytes) -> bool:
        """检测字节数据是否为音频格式"""
        # MP3: FF FB 或 FF F3 或 FF F2 开头
        # WAV: RIFF....WAVE
        # M4A: ftyp
        audio_signatures = [
            (b'\xff\xfb', 0),   # MP3
            (b'\xff\xf3', 0),   # MP3
            (b'\xff\xf2', 0),   # MP3
            (b'RIFF', 0),       # WAV
            (b'ftyp', 4),       # M4A
            (b'OggS', 0),       # OGG
        ]

        for sig, offset in audio_signatures:
            if len(data) > offset + len(sig) and data[offset:offset+len(sig)] == sig:
                return True

        return False

    def _is_image_bytes(self, data: bytes) -> bool:
        """检测字节数据是否为图片格式"""
        # JPEG: FF D8
        # PNG: 89 50 4E 47
        # GIF: 47 49 46 38
        # BMP: 42 4D
        # WebP: 52 49 46 46 (RIFF) + WEBP

        image_signatures = [
            (b'\xff\xd8', 0),           # JPEG
            (b'\x89\x50\x4e\x47', 0),  # PNG
            (b'\x47\x49\x46\x38', 0),  # GIF
            (b'\x42\x4d', 0),          # BMP
        ]

        for sig, offset in image_signatures:
            if len(data) > offset + len(sig) and data[offset:offset+len(sig)] == sig:
                return True

        # WebP: RIFF....WEBP
        if len(data) >= 12 and data[0:4] == b'RIFF' and data[8:12] == b'WEBP':
            return True

        return False

    def _compute_hash(self, data: Any) -> str:
        """计算数据的哈希值"""
        if isinstance(data, str):
            data = data.encode('utf-8')
        elif isinstance(data, (bytes, bytearray)):
            data = bytes(data)
        else:
            data = str(data).encode('utf-8')

        return hashlib.md5(data).hexdigest()

    def receive_text(self, text: str) -> ProcessedInput:
        """
        接收文本输入，直接返回标准化后的文本

        Args:
            text: 输入文本

        Returns:
            ProcessedInput: 标准化后的输入
        """
        if not text:
            return ProcessedInput(
                original_input=text,
                modality=ModalityType.TEXT,
                text="",
                confidence=0.0,
                metadata={"error": "空文本输入"},
                is_mock=False
            )

        # 去除首尾空白
        clean_text = text.strip()

        return ProcessedInput(
            original_input=text,
            modality=ModalityType.TEXT,
            text=clean_text,
            confidence=1.0,  # 文本输入置信度为1
            metadata={
                "original_length": len(text),
                "clean_length": len(clean_text)
            },
            is_mock=False
        )

    def receive_voice(self, audio_data: Any) -> ProcessedInput:
        """
        接收语音输入，调用语音识别服务（mock模式）

        Args:
            audio_data: 音频数据，可以是文件路径、字节数据或文件对象

        Returns:
            ProcessedInput: 标准化后的输入
        """
        # 计算音频哈希
        audio_hash = self._compute_hash(audio_data)

        # 如果配置了真实 API key，调用真实服务
        if self.speech_api_key:
            try:
                text, confidence = self._call_speech_api(audio_data)
                return ProcessedInput(
                    original_input=audio_data,
                    modality=ModalityType.VOICE,
                    text=text,
                    confidence=confidence,
                    metadata={
                        "api": "real",
                        "audio_hash": audio_hash
                    },
                    is_mock=False
                )
            except Exception as e:
                print(f"语音识别 API 调用失败: {e}，使用 mock 结果")

        # 使用 mock 识别
        text, confidence = self._get_mock_voice_response(audio_hash)

        return ProcessedInput(
            original_input=audio_data,
            modality=ModalityType.VOICE,
            text=text,
            confidence=confidence,
            metadata={
                "api": "mock",
                "audio_hash": audio_hash
            },
            is_mock=True
        )

    def receive_image(self, image_data: Any) -> ProcessedInput:
        """
        接收图片输入，调用 OCR 服务（mock模式）

        Args:
            image_data: 图片数据，可以是文件路径、字节数据或文件对象

        Returns:
            ProcessedInput: 标准化后的输入
        """
        # 计算图片哈希
        image_hash = self._compute_hash(image_data)

        # 如果配置了真实 API key，调用真实服务
        if self.ocr_api_key:
            try:
                text, confidence = self._call_ocr_api(image_data)
                return ProcessedInput(
                    original_input=image_data,
                    modality=ModalityType.IMAGE,
                    text=text,
                    confidence=confidence,
                    metadata={
                        "api": "real",
                        "image_hash": image_hash
                    },
                    is_mock=False
                )
            except Exception as e:
                print(f"OCR API 调用失败: {e}，使用 mock 结果")

        # 使用 mock 识别
        text, confidence = self._get_mock_image_response(image_hash)

        return ProcessedInput(
            original_input=image_data,
            modality=ModalityType.IMAGE,
            text=text,
            confidence=confidence,
            metadata={
                "api": "mock",
                "image_hash": image_hash
            },
            is_mock=True
        )

    def _call_speech_api(self, audio_data: Any) -> Tuple[str, float]:
        """
        调用真实语音识别 API

        Args:
            audio_data: 音频数据

        Returns:
            (识别文本, 置信度)

        Raises:
            Exception: API 调用失败时抛出
        """
        import requests

        # 这里需要根据实际的语音识别 API 实现
        # 以下为示例代码
        api_url = os.getenv("SPEECH_API_URL", "https://api.example.com/speech-to-text")

        # 如果是文件路径，读取文件内容
        if isinstance(audio_data, str) and os.path.exists(audio_data):
            with open(audio_data, "rb") as f:
                audio_bytes = f.read()
        elif isinstance(audio_data, (bytes, bytearray)):
            audio_bytes = bytes(audio_data)
        else:
            raise ValueError("不支持的音频数据类型")

        # 构建请求
        headers = {
            "Authorization": f"Bearer {self.speech_api_key}"
        }

        files = {
            "audio": ("audio.wav", audio_bytes, "audio/wav")
        }

        data = {
            "language": "zh-CN"
        }

        response = requests.post(
            api_url,
            headers=headers,
            files=files,
            data=data,
            timeout=30
        )

        if response.status_code != 200:
            raise Exception(f"语音识别 API 返回错误: {response.status_code}")

        result = response.json()

        return result.get("text", ""), result.get("confidence", 0.9)

    def _call_ocr_api(self, image_data: Any) -> Tuple[str, float]:
        """
        调用真实 OCR API

        Args:
            image_data: 图片数据

        Returns:
            (图片描述文本, 置信度)

        Raises:
            Exception: API 调用失败时抛出
        """
        import requests

        # 这里需要根据实际的 OCR API 实现
        # 以下为示例代码
        api_url = os.getenv("OCR_API_URL", "https://api.example.com/ocr")

        # 如果是文件路径，读取文件内容
        if isinstance(image_data, str) and os.path.exists(image_data):
            with open(image_data, "rb") as f:
                image_bytes = f.read()
        elif isinstance(image_data, (bytes, bytearray)):
            image_bytes = bytes(image_data)
        else:
            raise ValueError("不支持的图片数据类型")

        # 构建请求
        headers = {
            "Authorization": f"Bearer {self.ocr_api_key}"
        }

        files = {
            "image": ("image.png", image_bytes, "image/png")
        }

        response = requests.post(
            api_url,
            headers=headers,
            files=files,
            timeout=30
        )

        if response.status_code != 200:
            raise Exception(f"OCR API 返回错误: {response.status_code}")

        result = response.json()

        return result.get("text", ""), result.get("confidence", 0.9)

    def process(self, input_data: Any) -> ProcessedInput:
        """
        自动检测模态并处理输入

        Args:
            input_data: 输入数据

        Returns:
            ProcessedInput: 标准化后的输入
        """
        modality = self.detect_modality(input_data)

        if modality == ModalityType.TEXT:
            if isinstance(input_data, str):
                return self.receive_text(input_data)
            else:
                return self.receive_text(str(input_data))

        elif modality == ModalityType.VOICE:
            return self.receive_voice(input_data)

        elif modality == ModalityType.IMAGE:
            return self.receive_image(input_data)

        else:
            return ProcessedInput(
                original_input=input_data,
                modality=ModalityType.UNKNOWN,
                text="",
                confidence=0.0,
                metadata={"error": "无法识别的输入模态"},
                is_mock=False
            )


def main():
    """主函数：测试多模态输入处理器"""
    processor = MultiModalInput()

    print("=" * 60)
    print("互联网医院多模态输入处理器 - 测试")
    print("=" * 60)

    # 测试模态检测
    print("\n[1] 模态检测测试:")
    test_inputs = [
        "我想挂号预约专家",
        "voice:/path/to/audio.wav",
        "image:/path/to/image.jpg",
        "/path/to/audio.mp3",
        "/path/to/image.png",
        b'\xff\xd8\xff\xe0',  # JPEG header
        b'\x89\x50\x4e\x47',  # PNG header
    ]

    for inp in test_inputs:
        modality = processor.detect_modality(inp)
        print(f"    输入类型: {type(inp).__name__}, 值: {repr(inp)[:30]}...")
        print(f"    检测结果: {modality.value}")
        print()

    # 测试文本输入
    print("\n[2] 文本输入测试:")
    text_result = processor.receive_text("我想挂内分泌科专家号")
    print(f"    原始输入: {text_result.original_input}")
    print(f"    标准化文本: {text_result.text}")
    print(f"    置信度: {text_result.confidence}")
    print(f"    元数据: {text_result.metadata}")
    print(f"    Mock: {text_result.is_mock}")

    # 测试语音输入（mock）
    print("\n[3] 语音输入测试（mock模式）:")
    voice_result = processor.receive_voice("voice:测试音频内容")
    print(f"    标准化文本: {voice_result.text}")
    print(f"    置信度: {voice_result.confidence}")
    print(f"    元数据: {voice_result.metadata}")
    print(f"    Mock: {voice_result.is_mock}")

    # 测试图片输入（mock）
    print("\n[4] 图片输入测试（mock模式）:")
    image_result = processor.receive_image("image:测试图片内容")
    print(f"    标准化文本: {image_result.text}")
    print(f"    置信度: {image_result.confidence}")
    print(f"    元数据: {image_result.metadata}")
    print(f"    Mock: {image_result.is_mock}")

    # 测试自动处理
    print("\n[5] 自动处理测试:")
    auto_inputs = [
        "我要预约明天的专家号",
        "voice:这是语音输入",
        "image:这是图片输入",
    ]

    for inp in auto_inputs:
        result = processor.process(inp)
        print(f"    输入: {repr(inp)[:30]}")
        print(f"    模态: {result.modality.value}, 文本: {result.text}")
        print()


if __name__ == "__main__":
    main()