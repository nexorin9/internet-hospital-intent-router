"""
归因说明生成模块

根据分类结果+路由节点生成可读的归因说明。
支持模板生成 + 可选 LLM 润色。
"""

import json
import os
import re
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

# 尝试导入 dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# 尝试导入 LLM 相关
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


@dataclass
class ExplanationResult:
    """归因说明结果"""
    explanation: str
    confidence_level: str  # high, medium, low
    template_used: str  # 使用的模板名称
    polished: bool  # 是否经过 LLM 润色
    raw_explanation: Optional[str] = None  # 润色前的原始说明


# 默认归因模板（意图 -> 模板语句）
DEFAULT_TEMPLATES = {
    "挂号": [
        "根据您输入中的「{keywords}」关键词，系统判断您想要进行挂号预约。",
        "您提到了「{keywords}」，这与挂号服务相关，系统已将您路由至挂号服务节点。",
        "从您的描述「{keywords}」来看，您似乎需要预约挂号，系统已为您准备相关服务。"
    ],
    "咨询": [
        "基于您提到的「{keywords}」，系统判断您需要进行健康或用药方面的咨询。",
        "您的输入「{keywords}」涉及咨询类问题，系统已将您转至咨询客服。",
        "根据「{keywords}」的语义分析，这属于咨询类请求，系统已为您匹配咨询服务。"
    ],
    "改预约": [
        "您希望「{keywords}」，系统识别到这是一个修改预约的请求。",
        "从「{keywords}」来看，您需要更改已预约的服务时间，系统已路由至改签窗口。",
        "根据您的需求「{keywords}」，系统判断您想要修改预约，已为您打开预约变更页面。"
    ],
    "查报告": [
        "您输入的「{keywords}」与查询检查报告相关，系统已为您定位到报告查询服务。",
        "根据「{keywords}」的语义，系统判断您想要查询检验/检查报告。",
        "从您的描述「{keywords}」来看，这似乎是在询问报告结果，系统已为您打开报告查询通道。"
    ],
    "投诉": [
        "您表达的内容「{keywords}」显示您对服务有不满，系统已将您转至投诉处理通道。",
        "根据「{keywords}」的语义分析，这属于投诉类请求，系统已为您连接人工客服。",
        "您反馈的「{keywords}」已被系统识别为投诉建议，已提交至相关部门处理。"
    ],
    "其他": [
        "根据「{keywords}」，系统暂时归类为其他问题，如有需要可转接人工服务。",
        "您的输入「{keywords}」暂未匹配到具体服务类型，系统已转至通用咨询窗口。",
        "从「{keywords}」来看，这不属于常规分类已为您转至客服中心。"
    ]
}

# 置信度等级颜色映射（用于前端）
CONFIDENCE_COLORS = {
    "high": "#52c41a",   # 绿色
    "medium": "#faad14",  # 黄色
    "low": "#f5222d"      # 红色
}

# 置信度等级阈值
CONFIDENCE_THRESHOLDS = {
    "high": 0.8,
    "medium": 0.5
}


class ExplanationGenerator:
    """归因说明生成器"""

    def __init__(self, templates_path: Optional[str] = None):
        """
        初始化归因说明生成器

        Args:
            templates_path: 自定义模板配置文件路径
        """
        self.templates = self._load_templates(templates_path)
        self.llm_api_key = os.getenv("OPENAI_API_KEY")
        self.llm_api_url = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")
        self.llm_model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

    def _load_templates(self, templates_path: Optional[str] = None) -> Dict[str, List[str]]:
        """
        加载归因模板

        Args:
            templates_path: 自定义模板路径

        Returns:
            意图 -> 模板列表的映射
        """
        if templates_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            templates_path = os.path.join(base_dir, "data", "explanation_templates.json")

        try:
            with open(templates_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                templates = data.get("templates", {})
                # 合并默认模板和自定义模板
                merged = DEFAULT_TEMPLATES.copy()
                for intent, tpls in templates.items():
                    if isinstance(tpls, list):
                        merged[intent] = tpls
                return merged
        except (FileNotFoundError, json.JSONDecodeError):
            return DEFAULT_TEMPLATES.copy()

    def _get_confidence_level(self, confidence: float) -> str:
        """
        获取置信度等级

        Args:
            confidence: 置信度值 [0, 1]

        Returns:
            等级: high, medium, low
        """
        if confidence >= CONFIDENCE_THRESHOLDS["high"]:
            return "high"
        elif confidence >= CONFIDENCE_THRESHOLDS["medium"]:
            return "medium"
        else:
            return "low"

    def _extract_keywords(self, text: str, max_keywords: int = 5) -> str:
        """
        从文本中提取关键词（模拟）

        Args:
            text: 用户输入文本
            max_keywords: 最大关键词数量

        Returns:
            关键词字符串
        """
        # 简单实现：取文本中包含的医院业务关键词
        hospital_keywords = [
            "挂号", "预约", "专家", "科室", "门诊", "住院",
            "检查", "检验", "报告", "化验", "影像", "B超", "CT", "核磁",
            "取药", "缴费", "退费", "改签", "取消", "查询",
            "咨询", "投诉", "建议", "反馈",
            "医保", "自费", "建档", "挂号", "候诊",
            "医生", "护士", "药师", "主任", "主治"
        ]

        found = []
        text_lower = text.lower()
        for kw in hospital_keywords:
            if kw in text or kw in text_lower:
                found.append(kw)
                if len(found) >= max_keywords:
                    break

        if found:
            return "、".join(found)
        else:
            # 没有匹配到关键词时，截取原文本前20个字符
            return text[:20] + "..." if len(text) > 20 else text

    def _select_template(self, intent: str) -> str:
        """
        为意图选择一个模板（简单轮询）

        Args:
            intent: 意图名称

        Returns:
            模板字符串
        """
        templates = self.templates.get(intent, self.templates.get("其他", ["系统将您转至相关服务"]))
        # 简单轮询选择第一个
        return templates[0]

    def generate(
        self,
        text: str,
        intent: str,
        confidence: float,
        service_node_name: Optional[str] = None,
        use_llm_polish: bool = False
    ) -> ExplanationResult:
        """
        生成归因说明

        Args:
            text: 用户原始输入
            intent: 分类意图
            confidence: 分类置信度
            service_node_name: 服务节点名称（可选）
            use_llm_polish: 是否使用 LLM 润色

        Returns:
            ExplanationResult 归因说明结果
        """
        # 获取置信度等级
        confidence_level = self._get_confidence_level(confidence)

        # 提取关键词
        keywords = self._extract_keywords(text)

        # 选择模板并填充
        template_str = self._select_template(intent)
        raw_explanation = template_str.format(keywords=keywords)

        # 如果有服务节点名称，添加节点信息
        if service_node_name:
            raw_explanation = f"{raw_explanation} 当前为您匹配的服务是「{service_node_name}」。"

        # 置信度提示
        if confidence_level == "low":
            raw_explanation += "（注：系统对此分类的置信度较低，结果仅供参考，建议您确认或补充信息。）"
        elif confidence_level == "medium":
            raw_explanation += "（系统对此分类有一定把握，如需帮助可转接人工。）"

        result = ExplanationResult(
            explanation=raw_explanation,
            confidence_level=confidence_level,
            template_used=intent,
            polished=False,
            raw_explanation=raw_explanation
        )

        # 可选 LLM 润色
        if use_llm_polish and self.llm_api_key and HAS_REQUESTS:
            try:
                polished = self._polish_with_llm(raw_explanation, intent, text)
                result.explanation = polished
                result.polished = True
            except Exception:
                # LLM 润色失败时使用原始说明
                pass

        return result

    def _polish_with_llm(self, explanation: str, intent: str, original_text: str) -> str:
        """
        使用 LLM 润色归因说明

        Args:
            explanation: 原始归因说明
            intent: 意图
            original_text: 原始用户输入

        Returns:
            润色后的归因说明
        """
        prompt = f"""你是一个互联网医院的客服话术助手，负责将系统的归因说明润色得更自然、友好、易懂。

系统原始归因：「{explanation}」

患者原始输入：「{original_text}」

请将归因说明改写得更自然、友好，符合中国医院互联网服务的沟通习惯。
要求：
1. 语言简洁、口语化，像真人说话
2. 不使用"系统"等机械表述，改用"我"或"为您"等亲和说法
3. 保持信息准确，不改变原意
4. 字数控制在50字以内

请直接输出润色后的归因说明，不要添加解释。"""

        headers = {
            "Authorization": f"Bearer {self.llm_api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 200
        }

        response = requests.post(
            self.llm_api_url,
            headers=headers,
            json=payload,
            timeout=15
        )

        if response.status_code != 200:
            raise Exception(f"LLM API error: {response.status_code}")

        result = response.json()
        if "choices" in result and len(result["choices"]) > 0:
            return result["choices"][0]["message"]["content"].strip()
        else:
            raise Exception("Invalid LLM response")

    def generate_simple(self, text: str, intent: str, confidence: float) -> str:
        """
        简化版归因说明生成（无 LLM 润色）

        Args:
            text: 用户输入
            intent: 分类意图
            confidence: 置信度

        Returns:
            归因说明字符串
        """
        result = self.generate(text, intent, confidence, use_llm_polish=False)
        return result.explanation

    def batch_generate(
        self,
        items: List[Dict[str, Any]]
    ) -> List[ExplanationResult]:
        """
        批量生成归因说明

        Args:
            items: 列表，每项包含 text, intent, confidence, service_node_name

        Returns:
            归因说明结果列表
        """
        results = []
        for item in items:
            result = self.generate(
                text=item.get("text", ""),
                intent=item.get("intent", "其他"),
                confidence=item.get("confidence", 0.5),
                service_node_name=item.get("service_node_name"),
                use_llm_polish=False
            )
            results.append(result)
        return results


def main():
    """主函数：测试归因说明生成器"""
    generator = ExplanationGenerator()

    print("=" * 60)
    print("归因说明生成器 - 测试")
    print("=" * 60)

    print(f"\nLLM 润色: {'已配置' if generator.llm_api_key else '未配置'}")

    test_cases = [
        ("我想挂专家号", "挂号", 0.92, "挂号窗口"),
        ("请问这个药怎么吃", "咨询", 0.85, "用药咨询台"),
        ("帮我改一下预约时间", "改预约", 0.88, "改签窗口"),
        ("检查报告出来了吗", "查报告", 0.90, "报告查询机"),
        ("医生服务态度太差了", "投诉", 0.87, "投诉处理中心"),
        ("医院几点开门", "其他", 0.75, None),
        ("挂", "挂号", 0.35, "挂号窗口"),  # 低置信度case
    ]

    print("\n[归因说明生成测试]")
    for text, intent, confidence, node in test_cases:
        result = generator.generate(text, intent, confidence, node)
        print(f"\n  输入: 「{text}」")
        print(f"  意图: {intent}, 置信度: {confidence:.2%} ({result.confidence_level})")
        print(f"  服务节点: {node or '未指定'}")
        print(f"  归因说明: {result.explanation}")
        print(f"  模板: {result.template_used}")
        print(f"  LLM润色: {'是' if result.polished else '否'}")

    # 测试批量生成
    print("\n\n[批量生成测试]")
    batch_items = [
        {"text": "我想挂号", "intent": "挂号", "confidence": 0.9},
        {"text": "这个药怎么吃", "intent": "咨询", "confidence": 0.85},
        {"text": "帮我改时间", "intent": "改预约", "confidence": 0.88},
    ]
    results = generator.batch_generate(batch_items)
    for i, r in enumerate(results):
        print(f"  {i+1}. {r.explanation[:50]}...")


if __name__ == "__main__":
    main()
