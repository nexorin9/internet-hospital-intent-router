"""
集成测试：完整流程测试

测试从多模态输入 → 意图分类 → 路由的完整流程
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.multi_modal_input import MultiModalInput, ModalityType
from src.intent_classifier import IntentClassifier
from src.routing_engine import RoutingEngine


class IntegrationPipeline:
    """完整流程集成管道"""

    def __init__(self):
        self.multi_modal = MultiModalInput()
        self.classifier = IntentClassifier()
        self.routing_engine = RoutingEngine()

        # 训练分类器
        self.classifier.train()

    def process(self, input_data, modality_hint=None):
        """
        完整流程处理

        Args:
            input_data: 输入数据（文本、语音路径、图片路径）
            modality_hint: 模态提示（可选）

        Returns:
            包含完整处理结果的字典
        """
        # Step 1: 多模态输入处理
        if modality_hint:
            if modality_hint == "text":
                processed = self.multi_modal.receive_text(input_data)
            elif modality_hint == "voice":
                processed = self.multi_modal.receive_voice(input_data)
            elif modality_hint == "image":
                processed = self.multi_modal.receive_image(input_data)
            else:
                processed = self.multi_modal.process(input_data)
        else:
            processed = self.multi_modal.process(input_data)

        # Step 2: 意图分类
        intent, confidence = self.classifier.predict(processed.text)

        # Step 3: 路由
        route_result = self.routing_engine.route(intent, confidence, processed.text)

        return {
            "modality": processed.modality.value,
            "original_text": processed.text,
            "is_mock": processed.is_mock,
            "intent": intent,
            "confidence": confidence,
            "service_node": route_result.service_node.node_name,
            "explanation": route_result.explanation
        }


def test_text_input_integration():
    """测试文字输入完整流程"""
    print("\n[文字输入集成测试]")

    pipeline = IntegrationPipeline()

    test_cases = [
        "我想挂内分泌科专家号",
        "请问这个药怎么吃",
        "帮我改一下预约时间",
        "检查报告出来了吗",
        "我要投诉医生",
        "医院几点开门"
    ]

    passed = 0
    failed = 0

    for text in test_cases:
        try:
            result = pipeline.process(text, modality_hint="text")
            print(f"  输入: 「{text}」")
            print(f"    意图: {result['intent']}, 置信度: {result['confidence']:.2%}")
            print(f"    服务节点: {result['service_node']}")
            print(f"    归因说明: {result['explanation']}")
            passed += 1
        except Exception as e:
            print(f"  输入: 「{text}」")
            print(f"    错误: {e}")
            failed += 1

    print(f"  结果: {passed} 通过, {failed} 失败")
    return failed == 0


def test_voice_input_integration():
    """测试语音输入 mock 完整流程"""
    print("\n[语音输入 mock 集成测试]")

    pipeline = IntegrationPipeline()

    # 模拟语音输入（使用字符串作为音频内容）
    test_cases = [
        ("voice:我想挂号", "挂号"),
        ("voice:帮我改预约", "改预约"),
    ]

    passed = 0
    failed = 0

    for voice_input, expected_intent_hint in test_cases:
        try:
            result = pipeline.process(voice_input, modality_hint="voice")
            print(f"  输入: {voice_input}")
            print(f"    识别文本: {result['original_text']}")
            print(f"    意图: {result['intent']}, 置信度: {result['confidence']:.2%}")
            print(f"    服务节点: {result['service_node']}")
            print(f"    Mock模式: {result['is_mock']}")
            passed += 1
        except Exception as e:
            print(f"  输入: {voice_input}")
            print(f"    错误: {e}")
            failed += 1

    print(f"  结果: {passed} 通过, {failed} 失败")
    return failed == 0


def test_image_input_integration():
    """测试图片输入 mock 完整流程"""
    print("\n[图片输入 mock 集成测试]")

    pipeline = IntegrationPipeline()

    # 模拟图片输入（使用字符串作为图片内容）
    test_cases = [
        ("image:检查报告图片", "查报告"),
        ("image:处方单图片", "咨询"),
    ]

    passed = 0
    failed = 0

    for image_input, expected_intent_hint in test_cases:
        try:
            result = pipeline.process(image_input, modality_hint="image")
            print(f"  输入: {image_input}")
            print(f"    识别文本: {result['original_text']}")
            print(f"    意图: {result['intent']}, 置信度: {result['confidence']:.2%}")
            print(f"    服务节点: {result['service_node']}")
            print(f"    Mock模式: {result['is_mock']}")
            passed += 1
        except Exception as e:
            print(f"  输入: {image_input}")
            print(f"    错误: {e}")
            failed += 1

    print(f"  结果: {passed} 通过, {failed} 失败")
    return failed == 0


def test_return_format():
    """验证端到端返回格式正确"""
    print("\n[返回格式验证]")

    pipeline = IntegrationPipeline()

    result = pipeline.process("我想挂专家号", modality_hint="text")

    required_keys = [
        "modality",
        "original_text",
        "is_mock",
        "intent",
        "confidence",
        "service_node",
        "explanation"
    ]

    all_present = True
    for key in required_keys:
        if key not in result:
            print(f"  缺少字段: {key}")
            all_present = False

    if all_present:
        print(f"  所有必需字段都存在: {', '.join(required_keys)}")
        print(f"  示例返回:")
        for key, value in result.items():
            print(f"    {key}: {value}")
        return True
    return False


def test_auto_modality_detection():
    """测试自动模态检测"""
    print("\n[自动模态检测测试]")

    pipeline = IntegrationPipeline()

    test_cases = [
        ("我想挂号", "text"),
        ("voice:/path/to/audio.wav", "voice"),
        ("image:/path/to/image.png", "image"),
    ]

    passed = 0
    failed = 0

    for input_data, expected_modality in test_cases:
        try:
            result = pipeline.process(input_data)
            if result["modality"] == expected_modality:
                print(f"  输入: {input_data} -> 检测到: {result['modality']} (预期: {expected_modality}) ✓")
                passed += 1
            else:
                print(f"  输入: {input_data} -> 检测到: {result['modality']} (预期: {expected_modality}) ✗")
                failed += 1
        except Exception as e:
            print(f"  输入: {input_data} -> 错误: {e}")
            failed += 1

    print(f"  结果: {passed} 通过, {failed} 失败")
    return failed == 0


def main():
    """主函数：运行所有集成测试"""
    print("=" * 60)
    print("互联网医院意图路由器 - 集成测试")
    print("=" * 60)

    results = []

    results.append(("文字输入集成测试", test_text_input_integration()))
    results.append(("语音输入 mock 集成测试", test_voice_input_integration()))
    results.append(("图片输入 mock 集成测试", test_image_input_integration()))
    results.append(("返回格式验证", test_return_format()))
    results.append(("自动模态检测测试", test_auto_modality_detection()))

    print("\n" + "=" * 60)
    print("集成测试汇总")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("所有集成测试通过！")
        return 0
    else:
        print("部分测试失败，请检查上述输出。")
        return 1


if __name__ == "__main__":
    exit(main())