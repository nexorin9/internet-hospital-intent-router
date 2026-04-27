"""
路由规则引擎
根据意图分类结果，从规则表中查找对应服务节点，输出归因说明
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ServiceNode:
    """服务节点"""
    node_id: str
    node_name: str
    description: str
    params: List[str]
    contact: str
    wait_time_estimate: str
    priority: int

    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "node_name": self.node_name,
            "description": self.description,
            "params": self.params,
            "contact": self.contact,
            "wait_time_estimate": self.wait_time_estimate,
            "priority": self.priority
        }


@dataclass
class RouteResult:
    """路由结果"""
    service_node: ServiceNode
    explanation: str
    params: Dict
    intent: str
    confidence: float

    def to_dict(self) -> Dict:
        return {
            "service_node": self.service_node.to_dict(),
            "explanation": self.explanation,
            "params": self.params,
            "intent": self.intent,
            "confidence": self.confidence
        }


class RoutingEngine:
    """互联网医院意图路由引擎"""

    def __init__(self, rules_path: Optional[str] = None):
        """
        初始化路由引擎

        Args:
            rules_path: 路由规则配置文件路径
        """
        if rules_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            rules_path = os.path.join(base_dir, "data", "routing_rules.json")

        self.rules_path = rules_path
        self.rules: Dict = {}
        self._is_loaded = False

    def _load_rules(self) -> None:
        """加载路由规则"""
        if self._is_loaded:
            return

        try:
            with open(self.rules_path, "r", encoding="utf-8") as f:
                self.rules = json.load(f)
            self._is_loaded = True
        except FileNotFoundError:
            raise FileNotFoundError(f"路由规则文件未找到: {self.rules_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"路由规则文件格式错误: {e}")

    def reload_rules(self) -> None:
        """重新加载路由规则"""
        self._is_loaded = False
        self._load_rules()

    def get_intent_nodes(self, intent: str) -> List[ServiceNode]:
        """
        获取意图对应的服务节点列表（按优先级排序）

        Args:
            intent: 意图名称

        Returns:
            服务节点列表，按优先级排序
        """
        self._load_rules()

        intent_rules = self.rules.get("intents", {}).get(intent, {})
        nodes_data = intent_rules.get("service_nodes", [])

        nodes = []
        for node_data in nodes_data:
            node = ServiceNode(
                node_id=node_data["node_id"],
                node_name=node_data["node_name"],
                description=node_data["description"],
                params=node_data["params"],
                contact=node_data["contact"],
                wait_time_estimate=node_data.get("wait_time_estimate", "未知"),
                priority=node_data.get("priority", 99)
            )
            nodes.append(node)

        # 按优先级排序
        nodes.sort(key=lambda x: x.priority)
        return nodes

    def _generate_explanation(self, intent: str, keywords: str = "") -> str:
        """
        生成归因说明

        Args:
            intent: 意图名称
            keywords: 关键词

        Returns:
            归因说明文本
        """
        self._load_rules()

        templates = self.rules.get("explanation_templates", {})

        if intent in templates:
            template = templates[intent]
            return template.format(keywords=keywords if keywords else intent)
        else:
            return f"系统将您转至{intent}服务"

    def _get_confidence_level(self, confidence: float) -> str:
        """
        获取置信度等级

        Args:
            confidence: 置信度值

        Returns:
            置信度等级: high, medium, low
        """
        self._load_rules()

        thresholds = self.rules.get("confidence_thresholds", {
            "high": 0.8,
            "medium": 0.5,
            "low": 0.3
        })

        if confidence >= thresholds.get("high", 0.8):
            return "high"
        elif confidence >= thresholds.get("medium", 0.5):
            return "medium"
        else:
            return "low"

    def route(self, intent: str, confidence: float, keywords: str = "") -> RouteResult:
        """
        根据意图和置信度进行路由

        Args:
            intent: 意图名称
            confidence: 分类置信度
            keywords: 输入文本关键词（用于归因说明）

        Returns:
            RouteResult: 包含服务节点、归因说明等信息
        """
        self._load_rules()

        if not intent:
            raise ValueError("意图不能为空")

        # 获取服务节点
        nodes = self.get_intent_nodes(intent)
        if not nodes:
            raise ValueError(f"未找到意图 '{intent}' 对应的服务节点")

        # 选择主服务节点（优先级最高）
        primary_node = nodes[0]

        # 生成归因说明
        explanation = self._generate_explanation(intent, keywords)

        # 获取置信度等级
        confidence_level = self._get_confidence_level(confidence)

        # 构建参数
        params = {
            "intent": intent,
            "confidence": confidence,
            "confidence_level": confidence_level,
            "all_nodes_count": len(nodes),
            "keywords": keywords
        }

        return RouteResult(
            service_node=primary_node,
            explanation=explanation,
            params=params,
            intent=intent,
            confidence=confidence
        )

    def route_all_nodes(self, intent: str, confidence: float, keywords: str = "") -> List[RouteResult]:
        """
        获取意图对应的所有服务节点路由结果

        Args:
            intent: 意图名称
            confidence: 分类置信度
            keywords: 输入文本关键词

        Returns:
            所有服务节点的路由结果列表
        """
        self._load_rules()

        nodes = self.get_intent_nodes(intent)
        results = []

        for node in nodes:
            explanation = self._generate_explanation(intent, keywords)
            confidence_level = self._get_confidence_level(confidence)

            params = {
                "intent": intent,
                "confidence": confidence,
                "confidence_level": confidence_level,
                "node_priority": node.priority,
                "keywords": keywords
            }

            results.append(RouteResult(
                service_node=node,
                explanation=explanation,
                params=params,
                intent=intent,
                confidence=confidence
            ))

        return results

    def get_all_intents(self) -> List[str]:
        """获取所有已配置的意图列表"""
        self._load_rules()
        return list(self.rules.get("intents", {}).keys())

    def get_intent_count(self) -> int:
        """获取已配置的意图数量"""
        self._load_rules()
        return len(self.rules.get("intents", {}))


def main():
    """主函数：测试路由引擎"""
    engine = RoutingEngine()

    print("=" * 60)
    print("互联网医院意图路由引擎 - 测试")
    print("=" * 60)

    # 加载规则
    print(f"\n[1] 已加载 {engine.get_intent_count()} 个意图路由规则")
    print(f"    支持的意图: {', '.join(engine.get_all_intents())}")

    # 测试各类意图的路由
    test_cases = [
        ("挂号", 0.92, "我想挂专家号"),
        ("咨询", 0.85, "请问这个药怎么吃"),
        ("改预约", 0.88, "帮我改一下预约时间"),
        ("查报告", 0.90, "检查报告出来了吗"),
        ("投诉", 0.87, "我要投诉医生"),
        ("其他", 0.75, "医院几点开门"),
        ("挂号", 0.45, "挂"),  # 低置信度测试
    ]

    print("\n[2] 路由测试:")
    for intent, confidence, text in test_cases:
        try:
            result = engine.route(intent, confidence, text)
            print(f"\n    输入: 「{text}」")
            print(f"    意图: {result.intent}, 置信度: {result.confidence:.2%}")
            print(f"    路由节点: {result.service_node.node_name}")
            print(f"    节点描述: {result.service_node.description}")
            print(f"    联系方式: {result.service_node.contact}")
            print(f"    预计等待: {result.service_node.wait_time_estimate}")
            print(f"    归因说明: {result.explanation}")
            print(f"    置信度等级: {result.params['confidence_level']}")
        except Exception as e:
            print(f"\n    错误: {e}")

    # 测试获取所有节点
    print("\n\n[3] 测试一对多路由（挂号意图）:")
    all_results = engine.route_all_nodes("挂号", 0.9, "我想挂号")
    for i, r in enumerate(all_results, 1):
        print(f"    节点{i}: {r.service_node.node_name} (优先级: {r.service_node.priority})")


if __name__ == "__main__":
    main()