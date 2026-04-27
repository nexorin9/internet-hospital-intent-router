"""
互联网医院多模态意图路由器 - CLI 交互入口

支持文字、语音、图片三种输入模态的意图分类与路由。
提供单次分类、交互模式、批量测试三种运行模式。
"""

import argparse
import sys
import os
from typing import Optional, Tuple

# 添加 src 目录到路径，以便导入同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intent_classifier import IntentClassifier
from routing_engine import RoutingEngine
from multi_modal_input import MultiModalInput, ModalityType
from llm_classifier import LLMClassifier

# ANSI 颜色码（跨平台兼容）
class Colors:
    """终端颜色输出"""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    # 意图标签颜色
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"

    # 背景色
    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"

    @staticmethod
    def intent_color(intent: str) -> str:
        """根据意图返回对应颜色"""
        colors = {
            "挂号": Colors.GREEN,
            "咨询": Colors.CYAN,
            "改预约": Colors.YELLOW,
            "查报告": Colors.BLUE,
            "投诉": Colors.RED,
            "其他": Colors.MAGENTA,
        }
        return colors.get(intent, Colors.WHITE)

    @staticmethod
    def confidence_color(confidence: float) -> str:
        """根据置信度返回对应颜色"""
        if confidence >= 0.8:
            return Colors.GREEN
        elif confidence >= 0.5:
            return Colors.YELLOW
        else:
            return Colors.RED

    @staticmethod
    def confidence_bg(confidence: float) -> str:
        """根据置信度返回背景色"""
        if confidence >= 0.8:
            return Colors.BG_GREEN
        elif confidence >= 0.5:
            return Colors.BG_YELLOW
        else:
            return Colors.BG_RED


def print_banner():
    """打印banner"""
    banner = f"""
{Colors.CYAN}{Colors.BOLD}
╔══════════════════════════════════════════════════════════════╗
║     互联网医院多模态意图路由器 - CLI 交互入口                ║
║     Internet Hospital Intent Router - CLI Interface          ║
╚══════════════════════════════════════════════════════════════╝
{Colors.RESET}
"""
    print(banner)


def print_intent_label(intent: str):
    """打印带颜色的意图标签"""
    color = Colors.intent_color(intent)
    print(f"{Colors.BOLD}{color}[{intent}]{Colors.RESET}", end="")


def print_confidence(confidence: float):
    """打印置信度（带颜色和进度条）"""
    color = Colors.confidence_color(confidence)
    bg_color = Colors.confidence_bg(confidence)

    # 进度条（20个字符）
    bar_length = 20
    filled = int(bar_length * confidence)
    bar = "█" * filled + "░" * (bar_length - filled)

    confidence_percent = confidence * 100

    print(f"{Colors.BOLD}置信度: {color}{confidence_percent:5.1f}%{Colors.RESET} ", end="")
    print(f"{bg_color}{Colors.WHITE} {bar} {Colors.RESET}")


def print_routing_result(result, show_all_nodes: bool = False):
    """打印路由结果"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}─── 路由结果 ───{Colors.RESET}")

    # 意图标签
    print(f"意图: ", end="")
    print_intent_label(result.intent)
    print()

    # 置信度
    print_confidence(result.confidence)

    # 归因说明
    print(f"\n{Colors.BOLD}归因说明:{Colors.RESET} {result.explanation}")

    # 服务节点
    print(f"\n{Colors.BOLD}服务节点:{Colors.RESET}")
    node = result.service_node
    print(f"  {Colors.GREEN}▶{Colors.RESET} {Colors.BOLD}{node.node_name}{Colors.RESET}")
    print(f"    描述: {node.description}")
    print(f"    联系方式: {node.contact}")
    print(f"    预计等待: {node.wait_time_estimate}")

    # 显示所有可用节点（如果有一对多映射）
    if hasattr(result.params, 'get') and result.params.get('all_nodes_count', 1) > 1:
        print(f"\n{Colors.DIM}（共 {result.params['all_nodes_count']} 个可用服务节点）{Colors.RESET}")


def classify_text(
    text: str,
    classifier: IntentClassifier,
    routing_engine: RoutingEngine,
    llm_classifier: Optional[LLMClassifier] = None,
    confidence_threshold: float = 0.6
) -> Tuple[str, float, str]:
    """
    对文本进行意图分类和路由

    Returns:
        (intent, confidence, explanation)
    """
    # 多模态输入处理（标准化）
    multimodal = MultiModalInput()
    processed = multimodal.process(text)

    # 意图分类
    intent, confidence = classifier.predict(processed.text)

    # 如果置信度低于阈值，尝试LLM辅助
    explanation = ""
    if confidence < confidence_threshold and llm_classifier:
        try:
            llm_result = llm_classifier.fallback_classify(
                processed.text, intent, confidence
            )
            if llm_result.confidence > confidence:
                intent = llm_result.intent
                confidence = llm_result.confidence
                explanation = llm_result.explanation
        except Exception:
            pass  # LLM失败时使用原始结果

    # 路由
    routing_result = routing_engine.route(intent, confidence, processed.text)

    # 如果没有通过LLM获取归因说明，使用路由引擎的
    if not explanation:
        explanation = routing_result.explanation

    # 更新路由结果的归因说明
    routing_result.explanation = explanation

    return intent, confidence, routing_result


def handle_single_input(
    args,
    classifier: IntentClassifier,
    routing_engine: RoutingEngine,
    llm_classifier: Optional[LLMClassifier] = None
):
    """处理单次输入"""
    # 根据模态确定输入源
    if args.text:
        text = args.text
        modality_desc = "文字输入"
    elif args.voice:
        text = args.voice
        modality_desc = "语音输入"
    elif args.image:
        text = args.image
        modality_desc = "图片输入"
    else:
        print(f"{Colors.RED}错误: 请提供 --text、--voice 或 --image 参数{Colors.RESET}")
        return

    print(f"\n{Colors.BOLD}{Colors.CYAN}◆ {modality_desc}:{Colors.RESET} {text}")

    # 分类和路由
    intent, confidence, routing_result = classify_text(
        text, classifier, routing_engine, llm_classifier
    )

    # 打印结果
    print_routing_result(routing_result)

    # 额外信息
    if hasattr(routing_result.params, 'get'):
        if routing_result.params.get('confidence_level'):
            level = routing_result.params['confidence_level']
            level_color = Colors.confidence_color(confidence)
            print(f"\n{Colors.DIM}置信度等级: {level_color}{level}{Colors.RESET}")


def handle_interactive(
    classifier: IntentClassifier,
    routing_engine: RoutingEngine,
    llm_classifier: Optional[LLMClassifier] = None
):
    """处理交互模式"""
    print_banner()
    print(f"\n{Colors.GREEN}✓ 进入交互模式（输入 'quit' 或 'exit' 退出）{Colors.RESET}")
    print(f"{Colors.DIM}✓ 支持文字、语音(voice:...)、图片(image:...)输入{Colors.RESET}\n")

    while True:
        try:
            # 显示提示符
            print(f"{Colors.CYAN}>>> {Colors.RESET}", end="", flush=True)
            user_input = input().strip()

            # 退出命令
            if user_input.lower() in ['quit', 'exit', 'q', '退出']:
                print(f"\n{Colors.YELLOW}感谢使用，再见！{Colors.RESET}\n")
                break

            # 跳过空输入
            if not user_input:
                continue

            # 分类和路由
            intent, confidence, routing_result = classify_text(
                user_input, classifier, routing_engine, llm_classifier
            )

            # 打印结果
            print_routing_result(routing_result)
            print()

        except KeyboardInterrupt:
            print(f"\n\n{Colors.YELLOW}已退出交互模式{Colors.RESET}\n")
            break
        except Exception as e:
            print(f"\n{Colors.RED}错误: {str(e)}{Colors.RESET}\n")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="互联网医院多模态意图路由器 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --text "我想挂号"
  %(prog)s --voice "voice:帮我预约明天的专家号"
  %(prog)s --image "image:检查报告图片"
  %(prog)s --interactive
  %(prog)s --batch data/sample_intents.json
        """
    )

    # 输入模态参数（互斥）
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--text", "-t",
        type=str,
        help="文字输入"
    )
    input_group.add_argument(
        "--voice", "-v",
        type=str,
        help="语音输入（格式: voice:文本内容 或 音频文件路径）"
    )
    input_group.add_argument(
        "--image", "-i",
        type=str,
        help="图片输入（格式: image:图片描述 或 图片文件路径）"
    )

    # 交互模式
    parser.add_argument(
        "--interactive", "-I",
        action="store_true",
        help="进入交互模式"
    )

    # 批量测试
    parser.add_argument(
        "--batch", "-b",
        type=str,
        metavar="FILE",
        help="批量测试模式：指定包含测试样本的JSON文件路径"
    )

    # LLM配置
    parser.add_argument(
        "--llm-threshold",
        type=float,
        default=0.6,
        metavar="FLOAT",
        help="LLM辅助分类置信度阈值（默认: 0.6）"
    )

    # 显示详细信息的开关
    parser.add_argument(
        "--verbose", "-V",
        action="store_true",
        help="显示详细信息"
    )

    # 解析参数
    args = parser.parse_args()

    # 初始化组件
    try:
        print(f"{Colors.DIM}[初始化] 加载意图分类器...{Colors.RESET}")
        classifier = IntentClassifier()
        classifier.train()

        print(f"{Colors.DIM}[初始化] 加载路由引擎...{Colors.RESET}")
        routing_engine = RoutingEngine()

        print(f"{Colors.DIM}[初始化] 加载LLM分类器...{Colors.RESET}")
        llm_classifier = LLMClassifier(confidence_threshold=args.llm_threshold)

        if llm_classifier.api_key:
            print(f"{Colors.GREEN}[初始化] LLM API Key: 已配置{Colors.RESET}")
        else:
            print(f"{Colors.YELLOW}[初始化] LLM API Key: 未配置（将使用兜底规则）{Colors.RESET}")

        print()

    except Exception as e:
        print(f"{Colors.RED}初始化失败: {str(e)}{Colors.RESET}")
        sys.exit(1)

    # 根据参数选择运行模式
    if args.interactive:
        handle_interactive(classifier, routing_engine, llm_classifier)
    elif args.batch:
        handle_batch(args.batch, classifier, routing_engine, llm_classifier)
    elif args.text or args.voice or args.image:
        handle_single_input(args, classifier, routing_engine, llm_classifier)
    else:
        # 无参数时显示帮助
        print_banner()
        parser.print_help()
        print(f"\n{Colors.DIM}提示: 使用 --interactive 进入交互模式{Colors.RESET}")


def handle_batch(
    batch_file: str,
    classifier: IntentClassifier,
    routing_engine: RoutingEngine,
    llm_classifier: Optional[LLMClassifier] = None
):
    """处理批量测试"""
    import json

    if not os.path.exists(batch_file):
        print(f"{Colors.RED}错误: 文件不存在: {batch_file}{Colors.RESET}")
        return

    try:
        with open(batch_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 支持多种数据格式
        if isinstance(data, list):
            samples = data
        else:
            # 合并所有样本类型
            samples = []
            for key in ["samples", "voice_samples", "image_samples", "edge_cases"]:
                samples.extend(data.get(key, []))

        if not samples:
            print(f"{Colors.YELLOW}警告: 文件中未找到测试样本{Colors.RESET}")
            return

        print(f"\n{Colors.BOLD}{Colors.CYAN}批量测试模式{Colors.RESET}")
        print(f"{Colors.DIM}共 {len(samples)} 个测试样本{Colors.RESET}\n")

        # 统计各类意图
        intent_stats = {}
        correct = 0
        total = len(samples)

        # 按意图统计（用于计算召回率）
        intent_correct = {}  # 每个意图的正确数
        intent_total = {}    # 每个意图的总数

        for idx, sample in enumerate(samples, 1):
            text = sample.get("text", "")
            expected_intent = sample.get("expected_intent", "")

            # 统计意图总数
            intent_total[expected_intent] = intent_total.get(expected_intent, 0) + 1

            print(f"{Colors.BOLD}[{idx}/{total}]{Colors.RESET} ", end="")

            # 分类
            intent, confidence, routing_result = classify_text(
                text, classifier, routing_engine, llm_classifier
            )

            # 判断是否正确
            is_correct = intent == expected_intent
            if is_correct:
                correct += 1
                intent_correct[expected_intent] = intent_correct.get(expected_intent, 0) + 1
                status = f"{Colors.GREEN}✓{Colors.RESET}"
            else:
                status = f"{Colors.RED}✗{Colors.RESET}"

            print(f"{status} ", end="")
            print_intent_label(intent)
            print(f" ({confidence:.0%}) ", end="")
            if not is_correct:
                print(f"{Colors.DIM}期望: {expected_intent}{Colors.RESET} ", end="")
            print(f"- {Colors.DIM}{text[:30]}{Colors.RESET}")

        # 汇总报告
        accuracy = correct / total if total > 0 else 0
        print(f"\n{Colors.BOLD}{Colors.CYAN}─── 测试结果汇总 ───{Colors.RESET}")
        print(f"总计: {total} 个样本")
        print(f"正确: {Colors.GREEN}{correct}{Colors.RESET} 个")
        print(f"错误: {Colors.RED}{total - correct}{Colors.RESET} 个")
        print(f"准确率: {Colors.BOLD}{accuracy:.1%}{Colors.RESET}")

        # 计算并显示各类别的召回率
        if intent_total:
            print(f"\n{Colors.BOLD}─── 召回率（按意图）───{Colors.RESET}")
            for intent_name in sorted(intent_total.keys()):
                correct_count = intent_correct.get(intent_name, 0)
                total_count = intent_total[intent_name]
                recall = correct_count / total_count if total_count > 0 else 0
                intent_color = Colors.intent_color(intent_name)
                print(f"  {intent_color}[{intent_name}]{Colors.RESET}: {correct_count}/{total_count} = {Colors.BOLD}{recall:.1%}{Colors.RESET}")

    except json.JSONDecodeError as e:
        print(f"{Colors.RED}JSON解析错误: {str(e)}{Colors.RESET}")
    except Exception as e:
        print(f"{Colors.RED}批量测试失败: {str(e)}{Colors.RESET}")


if __name__ == "__main__":
    main()