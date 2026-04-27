"""
互联网医院多模态意图路由器 - 统一入口

支持 API 模式和 CLI 模式运行：
  python app.py --mode api    # 启动 Flask API 服务
  python app.py --mode cli    # 启动 CLI 交互界面

也可以直接运行模块：
  python -m src.api_server    # API 模式
  python -m src.cli          # CLI 模式
"""

import argparse
import sys
import os

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def run_api_mode(port: int = None, debug: bool = False):
    """启动 API 服务模式"""
    # 导入 API 服务器模块
    from src.api_server import app

    if port is None:
        port = int(os.environ.get("PORT", 5000))
    if not debug:
        debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

    print("=" * 50)
    print("互联网医院多模态意图路由器 - API 服务")
    print("=" * 50)
    print(f"服务地址: http://0.0.0.0:{port}")
    print(f"调试模式: {debug}")
    print("\n可用接口:")
    print("  GET  /          - 服务信息")
    print("  GET  /health    - 健康检查")
    print("  GET  /intents   - 获取支持的意图列表")
    print("  POST /classify  - 意图分类（支持 text/voice/image）")
    print("=" * 50)

    app.run(host="0.0.0.0", port=port, debug=debug)


def run_cli_mode(passed_args: list = None):
    """启动 CLI 交互模式"""
    # 动态导入 CLI 模块的 main 函数
    from src import cli

    if passed_args is not None:
        sys.argv = ["cli"] + passed_args
    cli.main()


def main():
    """主入口函数"""
    # 首先手动检测是否有 -h/--help
    if "-h" in sys.argv or "--help" in sys.argv:
        # 显示帮助信息
        help_text = """互联网医院多模态意图路由器 - 统一入口

用法:
  python app.py --mode api    # 启动 Flask API 服务
  python app.py --mode cli    # 启动 CLI 交互界面

API 模式选项:
  --port, -p PORT   API 服务端口（默认 5000）
  --debug, -d       启用调试模式

CLI 模式选项:
  -t, --text TEXT   文字输入
  -v, --voice TEXT  语音输入
  -i, --image TEXT  图片输入
  -I, --interactive 交互模式
  -b, --batch FILE  批量测试

示例:
  python app.py --mode api --port 8080
  python app.py --mode cli -t "我想挂号"
  python app.py --mode cli --interactive

也可直接运行模块:
  python -m src.api_server    # API 模式
  python -m src.cli           # CLI 模式
"""
        print(help_text)
        return

    # 使用 parse_known_args 来允许未知的参数（会传递给子模块）
    parser = argparse.ArgumentParser(
        description="互联网医院多模态意图路由器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False  # 禁用自动 -h/--help，因为我们自定义了
    )

    # 运行模式
    parser.add_argument(
        "--mode", "-m",
        choices=["api", "cli"],
        dest="mode",
        help="运行模式: api (HTTP API 服务) 或 cli (命令行交互)"
    )

    # API 模式参数
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=None,
        dest="port",
        help="API 服务端口（仅 api 模式有效，默认 5000）"
    )

    parser.add_argument(
        "--debug", "-d",
        action="store_true",
        dest="debug",
        help="启用调试模式（仅 api 模式有效）"
    )

    # 解析已知参数，剩余的会保存在 namespace 中
    known, unknown = parser.parse_known_args()

    # 如果未指定模式，尝试自动检测
    if not known.mode:
        # 检查是否有 CLI 特征参数
        if unknown and unknown[0] in ("-t", "--text", "-v", "--voice", "-i", "--image", "--interactive", "-I", "--batch", "-b"):
            known.mode = "cli"
        elif sys.stdin.isatty():
            print("未指定运行模式，默认为 API 服务模式")
            print("提示: 使用 --mode cli 进入 CLI 交互模式")
            print()
            known.mode = "api"
        else:
            known.mode = "cli"

    # 根据模式运行
    if known.mode == "api":
        run_api_mode(port=known.port, debug=known.debug)
    else:
        run_cli_mode(passed_args=unknown)


if __name__ == "__main__":
    main()
