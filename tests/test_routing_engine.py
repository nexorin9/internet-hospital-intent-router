"""
单元测试：路由引擎
测试路由规则表加载和匹配，验证意图→服务节点的映射正确，测试优先级排序
"""

import unittest
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.routing_engine import RoutingEngine, ServiceNode, RouteResult


class TestRoutingEngine(unittest.TestCase):
    """路由引擎测试类"""

    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        cls.engine = RoutingEngine()

    def test_load_rules(self):
        """测试路由规则加载"""
        self.assertTrue(self.engine.rules is not None)
        self.assertIn("intents", self.engine.rules)
        self.assertIn("confidence_thresholds", self.engine.rules)
        self.assertIn("explanation_templates", self.engine.rules)

    def test_get_all_intents(self):
        """测试获取所有意图"""
        intents = self.engine.get_all_intents()
        expected_intents = ["挂号", "咨询", "改预约", "查报告", "投诉", "其他"]
        for intent in expected_intents:
            self.assertIn(intent, intents)

    def test_get_intent_count(self):
        """测试意图数量"""
        count = self.engine.get_intent_count()
        self.assertEqual(count, 6)

    def test_get_intent_nodes_existing(self):
        """测试获取已存在意图的服务节点"""
        nodes = self.engine.get_intent_nodes("挂号")
        self.assertIsInstance(nodes, list)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0].node_id, "registration")
        self.assertEqual(nodes[1].node_id, "appointment_registration")

    def test_get_intent_nodes_nonexistent(self):
        """测试获取不存在的意图"""
        nodes = self.engine.get_intent_nodes("不存在的意图")
        self.assertEqual(nodes, [])

    def test_node_priority_order(self):
        """测试服务节点按优先级排序"""
        nodes = self.engine.get_intent_nodes("挂号")
        self.assertLess(nodes[0].priority, nodes[1].priority)

    def test_service_node_properties(self):
        """测试服务节点属性完整"""
        nodes = self.engine.get_intent_nodes("挂号")
        node = nodes[0]
        self.assertEqual(node.node_id, "registration")
        self.assertEqual(node.node_name, "挂号服务")
        self.assertIn("params", dir(node))
        self.assertIn("contact", dir(node))
        self.assertIn("wait_time_estimate", dir(node))

    def test_route_basic(self):
        """测试基本路由功能"""
        result = self.engine.route("挂号", 0.92, "我想挂专家号")
        self.assertIsInstance(result, RouteResult)
        self.assertEqual(result.intent, "挂号")
        self.assertEqual(result.confidence, 0.92)
        self.assertEqual(result.service_node.node_id, "registration")
        self.assertIn("挂号", result.explanation)

    def test_route_all_intents(self):
        """测试所有意图的路由"""
        intents = ["挂号", "咨询", "改预约", "查报告", "投诉", "其他"]
        for intent in intents:
            with self.subTest(intent=intent):
                result = self.engine.route(intent, 0.85, "测试文本")
                self.assertEqual(result.intent, intent)
                self.assertIsNotNone(result.service_node)

    def test_route_with_low_confidence(self):
        """测试低置信度路由"""
        result = self.engine.route("挂号", 0.45, "挂")
        self.assertEqual(result.intent, "挂号")
        self.assertEqual(result.confidence, 0.45)
        self.assertEqual(result.params["confidence_level"], "low")

    def test_route_with_high_confidence(self):
        """测试高置信度路由"""
        result = self.engine.route("挂号", 0.95, "我想挂心内科专家号")
        self.assertEqual(result.params["confidence_level"], "high")

    def test_route_empty_intent_raises(self):
        """测试空意图抛出异常"""
        with self.assertRaises(ValueError):
            self.engine.route("", 0.9, "test")

    def test_route_nonexistent_intent_raises(self):
        """测试不存在的意图抛出异常"""
        with self.assertRaises(ValueError):
            self.engine.route("不存在的意图", 0.9, "test")

    def test_route_all_nodes(self):
        """测试获取所有服务节点"""
        results = self.engine.route_all_nodes("挂号", 0.9, "我想挂号")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].service_node.node_id, "registration")
        self.assertEqual(results[1].service_node.node_id, "appointment_registration")

    def test_route_all_nodes_count(self):
        """测试路由结果包含所有节点数量"""
        result = self.engine.route("挂号", 0.9, "我想挂号")
        self.assertEqual(result.params["all_nodes_count"], 2)

    def test_confidence_level_thresholds(self):
        """测试置信度等级划分"""
        result = self.engine.route("挂号", 0.92, "test")
        self.assertEqual(result.params["confidence_level"], "high")
        result = self.engine.route("挂号", 0.65, "test")
        self.assertEqual(result.params["confidence_level"], "medium")
        result = self.engine.route("挂号", 0.35, "test")
        self.assertEqual(result.params["confidence_level"], "low")

    def test_explanation_templates(self):
        """测试归因说明模板"""
        result = self.engine.route("挂号", 0.9, "专家号")
        self.assertIn("专家号", result.explanation)
        self.assertIn("挂号", result.explanation)

        result = self.engine.route("咨询", 0.9, "用药")
        self.assertIn("咨询", result.explanation)

        result = self.engine.route("改预约", 0.9, "时间")
        self.assertIn("预约", result.explanation)

        result = self.engine.route("查报告", 0.9, "报告")
        self.assertIn("报告", result.explanation)

        result = self.engine.route("投诉", 0.9, "投诉")
        self.assertIn("投诉", result.explanation)

        result = self.engine.route("其他", 0.9, "咨询")
        self.assertIsInstance(result.explanation, str)

    def test_route_result_to_dict(self):
        """测试路由结果转换为字典"""
        result = self.engine.route("挂号", 0.9, "专家号")
        d = result.to_dict()
        self.assertIn("service_node", d)
        self.assertIn("explanation", d)
        self.assertIn("params", d)
        self.assertIn("intent", d)
        self.assertIn("confidence", d)
        self.assertEqual(d["intent"], "挂号")
        self.assertEqual(d["confidence"], 0.9)

    def test_service_node_to_dict(self):
        """测试服务节点转换为字典"""
        nodes = self.engine.get_intent_nodes("挂号")
        node = nodes[0]
        d = node.to_dict()
        self.assertIn("node_id", d)
        self.assertIn("node_name", d)
        self.assertIn("description", d)
        self.assertIn("params", d)
        self.assertIn("contact", d)
        self.assertIn("wait_time_estimate", d)
        self.assertIn("priority", d)

    def test_reload_rules(self):
        """测试重新加载规则"""
        self.engine.reload_rules()
        intents = self.engine.get_all_intents()
        self.assertEqual(len(intents), 6)

    def test_multiple_intents_different_nodes(self):
        """测试不同意图对应不同服务节点"""
        registration_result = self.engine.route("挂号", 0.9, "挂号")
        consultation_result = self.engine.route("咨询", 0.9, "咨询")
        report_result = self.engine.route("查报告", 0.9, "查报告")

        self.assertNotEqual(
            registration_result.service_node.node_id,
            consultation_result.service_node.node_id
        )
        self.assertNotEqual(
            consultation_result.service_node.node_id,
            report_result.service_node.node_id
        )

    def test_intent_node_mapping_completeness(self):
        """测试所有意图都有服务节点映射"""
        intents = self.engine.get_all_intents()
        for intent in intents:
            with self.subTest(intent=intent):
                nodes = self.engine.get_intent_nodes(intent)
                self.assertGreater(len(nodes), 0, f"意图 {intent} 缺少服务节点映射")


class TestRoutingEngineOneToManyMapping(unittest.TestCase):
    """一对多映射测试类"""

    def setUp(self):
        self.engine = RoutingEngine()

    def test_registration_has_two_nodes(self):
        """测试挂号意图有两个服务节点"""
        nodes = self.engine.get_intent_nodes("挂号")
        self.assertEqual(len(nodes), 2)

    def test_consultation_has_two_nodes(self):
        """测试咨询意图有两个服务节点"""
        nodes = self.engine.get_intent_nodes("咨询")
        self.assertEqual(len(nodes), 2)

    def test_appointment_modify_has_two_nodes(self):
        """测试改预约意图有两个服务节点"""
        nodes = self.engine.get_intent_nodes("改预约")
        self.assertEqual(len(nodes), 2)

    def test_report_query_has_two_nodes(self):
        """测试查报告意图有两个服务节点"""
        nodes = self.engine.get_intent_nodes("查报告")
        self.assertEqual(len(nodes), 2)

    def test_complaint_has_two_nodes(self):
        """测试投诉意图有两个服务节点"""
        nodes = self.engine.get_intent_nodes("投诉")
        self.assertEqual(len(nodes), 2)

    def test_other_has_two_nodes(self):
        """测试其他意图有两个服务节点"""
        nodes = self.engine.get_intent_nodes("其他")
        self.assertEqual(len(nodes), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
