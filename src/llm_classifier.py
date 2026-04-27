"""
LLM 辅助意图分类模块

当贝叶斯分类置信度低于阈值时，调用 LLM 接口重新分类并返回归因说明。
支持读取 .env 配置，无 API key 时返回兜底结果。
"""

import json
import os
import re
import time
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass

# 尝试导入 dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv 未安装时跳过

# 意图列表（与 intent_classifier.py 保持一致）
SUPPORTED_INTENTS = ["挂号", "咨询", "改预约", "查报告", "投诉", "其他"]

# 默认置信度阈值
DEFAULT_CONFIDENCE_THRESHOLD = 0.6

# LLM API 配置
DEFAULT_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-3.5-turbo"
DEFAULT_TIMEOUT = 30


@dataclass
class LLMClassificationResult:
    """LLM 分类结果"""
    intent: str
    confidence: float
    explanation: str
    raw_response: Optional[str] = None


class LLMClassifier:
    """LLM 辅助意图分类器"""

    def __init__(
        self,
        api_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    ):
        """
        初始化 LLM 分类器

        Args:
            api_url: LLM API 地址，默认使用 OPENAI_API_URL 环境变量
            model: 模型名称，默认使用 OPENAI_MODEL 环境变量
            timeout: 请求超时时间（秒）
            confidence_threshold: 置信度阈值，低于此值触发 LLM 辅助
        """
        self.api_url = api_url or os.getenv("OPENAI_API_URL") or DEFAULT_API_URL
        self.model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.confidence_threshold = confidence_threshold
        self.api_key = os.getenv("OPENAI_API_KEY")

    def _build_prompt(self, text: str) -> str:
        """
        构建分类提示词

        Args:
            text: 用户输入文本

        Returns:
            格式化后的提示词
        """
        intents_str = "、".join(SUPPORTED_INTENTS)
        return f"""你是一个互联网医院患者意图分类助手。

患者的输入可能是文字、语音转文本或图片描述。

请根据患者输入判断其意图，只能选择以下类别之一：
{intents_str}

意图定义：
- 挂号：预约专家号、科室号、建档等
- 咨询：用药咨询、检查结果咨询、健康问题咨询等
- 改预约：修改预约时间、取消预约、换科室等
- 查报告：查询检查报告、化验单、影像报告等
- 投诉：对服务态度、收费、等候时间等不满
- 其他：不属于以上类别的其他问题，如医院位置、营业时间等

患者输入：「{text}」

请只输出 JSON 格式的分类结果，格式如下：
{{"intent": "意图类别", "confidence": 0.0-1.0之间的置信度, "explanation": "归因说明，简要解释为什么判断为这个意图"}}

不要输出其他内容。"""

    def call_llm_api(self, text: str) -> Dict[str, Any]:
        """
        调用 LLM API

        Args:
            text: 用户输入文本

        Returns:
            API 响应字典

        Raises:
            Exception: API 调用失败时抛出异常
        """
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 未设置")

        import requests

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": self._build_prompt(text)}
            ],
            "temperature": 0.3,
            "max_tokens": 500
        }

        start_time = time.time()
        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=self.timeout
            )
            elapsed = time.time() - start_time

            if response.status_code != 200:
                raise Exception(f"API 返回错误状态码: {response.status_code}, 响应: {response.text}")

            result = response.json()

            # 提取响应内容
            if "choices" in result and len(result["choices"]) > 0:
                content = result["choices"][0]["message"]["content"]
                return {
                    "content": content,
                    "elapsed": elapsed,
                    "model": result.get("model", self.model)
                }
            else:
                raise Exception(f"API 响应格式异常: {result}")

        except requests.Timeout:
            raise Exception(f"API 请求超时（{self.timeout}秒）")
        except requests.RequestException as e:
            raise Exception(f"API 请求失败: {str(e)}")

    def _parse_llm_response(self, content: str) -> Dict[str, Any]:
        """
        解析 LLM 返回的 JSON 内容

        Args:
            content: LLM 返回的原始文本

        Returns:
            解析后的字典
        """
        # 尝试提取 JSON
        json_match = re.search(r'\{[^{}]*"intent"[^{}]*"confidence"[^{}]*"explanation"[^{}]*\}', content, re.DOTALL)
        if json_match:
            json_str = json_match.group()
        else:
            # 尝试直接解析整个 content
            json_str = content.strip()

        try:
            result = json.loads(json_str)
            # 验证并规范化
            intent = result.get("intent", "其他")
            confidence = float(result.get("confidence", 0.5))
            explanation = result.get("explanation", "")

            # 验证意图是否在支持列表中
            if intent not in SUPPORTED_INTENTS:
                # 尝试模糊匹配
                intent_lower = intent.lower()
                if "挂号" in intent_lower or "预约" in intent_lower:
                    intent = "挂号"
                elif "咨询" in intent_lower or "问" in intent_lower or "怎么" in intent_lower:
                    intent = "咨询"
                elif "改" in intent_lower or "取消" in intent_lower or "换" in intent_lower:
                    intent = "改预约"
                elif "报告" in intent_lower or "结果" in intent_lower or "查" in intent_lower:
                    intent = "查报告"
                elif "投诉" in intent_lower or "不满" in intent_lower:
                    intent = "投诉"
                else:
                    intent = "其他"

            # 限制置信度范围
            confidence = max(0.0, min(1.0, confidence))

            return {
                "intent": intent,
                "confidence": confidence,
                "explanation": explanation
            }
        except (json.JSONDecodeError, ValueError) as e:
            raise Exception(f"无法解析 LLM 响应: {content}, 错误: {str(e)}")

    def classify_with_llm(self, text: str) -> LLMClassificationResult:
        """
        使用 LLM 进行意图分类

        Args:
            text: 用户输入文本

        Returns:
            LLMClassificationResult 分类结果

        Raises:
            Exception: LLM 调用失败时抛出
        """
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 未设置，请检查 .env 文件")

        response = self.call_llm_api(text)
        parsed = self._parse_llm_response(response["content"])

        return LLMClassificationResult(
            intent=parsed["intent"],
            confidence=parsed["confidence"],
            explanation=parsed["explanation"],
            raw_response=response["content"]
        )

    def fallback_classify(self, text: str, original_intent: str, original_confidence: float) -> LLMClassificationResult:
        """
        当贝叶斯分类置信度低于阈值时，触发 LLM 辅助分类

        Args:
            text: 用户输入文本
            original_intent: 贝叶斯分类的原始意图
            original_confidence: 贝叶斯分类的原始置信度

        Returns:
            LLMClassificationResult 分类结果（包含归因说明）
        """
        if not self.api_key:
            # 无 API key 时返回基于规则的兜底结果
            return self._rule_based_fallback(text, original_intent, original_confidence)

        try:
            return self.classify_with_llm(text)
        except Exception as e:
            # LLM 调用失败时返回兜底结果
            return self._rule_based_fallback(text, original_intent, original_confidence, str(e))

    def _rule_based_fallback(self, text: str, original_intent: str, original_confidence: float, error_msg: str = None) -> LLMClassificationResult:
        """
        基于规则的兜底分类（无 API key 或 LLM 调用失败时使用）

        Args:
            text: 用户输入文本
            original_intent: 原始意图
            original_confidence: 原始置信度
            error_msg: 错误信息（如果有）

        Returns:
            LLMClassificationResult 兜底分类结果
        """
        # 简单的关键词匹配规则
        text_lower = text.lower()

        # 挂号相关关键词
        registration_keywords = ["挂号", "预约", "专家", "科室", "建档", "门诊"]
        # 咨询相关关键词
        consult_keywords = ["怎么", "如何", "是否", "可以", "能不能", "要不要", "咨询", "问", "注意", "注意什么", "副作用"]
        # 改预约相关关键词
        reschedule_keywords = ["改", "换", "取消", "重新约", "改时间", "换时间"]
        # 查报告相关关键词
        report_keywords = ["报告", "结果", "出来了吗", "查", "取", "打印"]
        # 投诉相关关键词
        complaint_keywords = ["投诉", "不满", "太差", "态度", "问题", "多收", "乱收费"]

        intent_from_keyword = None

        # 按优先级检查关键词
        for keyword in complaint_keywords:
            if keyword in text_lower:
                intent_from_keyword = "投诉"
                break

        if not intent_from_keyword:
            for keyword in reschedule_keywords:
                if keyword in text_lower:
                    intent_from_keyword = "改预约"
                    break

        if not intent_from_keyword:
            for keyword in report_keywords:
                if keyword in text_lower:
                    intent_from_keyword = "查报告"
                    break

        if not intent_from_keyword:
            for keyword in registration_keywords:
                if keyword in text_lower:
                    intent_from_keyword = "挂号"
                    break

        if not intent_from_keyword:
            for keyword in consult_keywords:
                if keyword in text_lower:
                    intent_from_keyword = "咨询"
                    break

        # 如果没有匹配到关键词，保留原始意图
        final_intent = intent_from_keyword or original_intent or "其他"

        # 构建归因说明
        if error_msg:
            explanation = f"LLM 调用失败（{error_msg}），基于关键词规则辅助判断：文本中包含与「{final_intent}」相关的表述。"
        else:
            explanation = f"未配置 LLM API key，基于关键词规则辅助判断：文本中包含与「{final_intent}」相关的表述。"

        # 如果关键词匹配与原始意图不同，说明原因
        if intent_from_keyword and intent_from_keyword != original_intent:
            explanation += f"（原始分类「{original_intent}」置信度 {original_confidence:.2%}，关键词更倾向「{intent_from_keyword}」）"

        return LLMClassificationResult(
            intent=final_intent,
            confidence=0.5,  # 兜底结果使用中等置信度
            explanation=explanation,
            raw_response=None
        )

    def should_use_llm(self, confidence: float) -> bool:
        """
        判断是否应该使用 LLM 辅助分类

        Args:
            confidence: 当前置信度

        Returns:
            True 表示需要 LLM 辅助
        """
        return confidence < self.confidence_threshold

    def get_confidence_threshold(self) -> float:
        """获取置信度阈值"""
        return self.confidence_threshold


def main():
    """主函数：测试 LLM 分类器"""
    classifier = LLMClassifier()

    print("=" * 50)
    print("互联网医院 LLM 辅助意图分类器 - 测试")
    print("=" * 50)

    print(f"\nAPI Key 状态: {'已配置' if classifier.api_key else '未配置'}")
    print(f"API URL: {classifier.api_url}")
    print(f"模型: {classifier.model}")
    print(f"置信度阈值: {classifier.confidence_threshold}")

    # 测试用例
    test_cases = [
        "我想挂号",
        "这个药怎么吃",
        "帮我改一下预约时间",
        "检查报告出来了吗",
        "医生服务态度太差了",
        "医院几点开门"
    ]

    print("\n[测试分类结果]")
    for text in test_cases:
        print(f"\n输入: 「{text}」")
        try:
            if classifier.api_key:
                result = classifier.classify_with_llm(text)
                print(f"  意图: {result.intent}")
                print(f"  置信度: {result.confidence:.2%}")
                print(f"  归因: {result.explanation}")
            else:
                result = classifier.fallback_classify(text, "其他", 0.3)
                print(f"  [兜底模式]")
                print(f"  意图: {result.intent}")
                print(f"  置信度: {result.confidence:.2%}")
                print(f"  归因: {result.explanation}")
        except Exception as e:
            print(f"  错误: {str(e)}")

    # 测试置信度阈值判断
    print("\n[置信度阈值测试]")
    for conf in [0.3, 0.5, 0.6, 0.7, 0.9]:
        should_use = classifier.should_use_llm(conf)
        print(f"  置信度 {conf:.2f} {'需要' if should_use else '不需要'} LLM 辅助")


if __name__ == "__main__":
    main()