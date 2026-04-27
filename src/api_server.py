"""
Flask HTTP API 服务

提供 REST API 接口：
- POST /classify：接收多模态输入，进行意图分类和路由
- GET /health：健康检查
- GET /intents：返回支持的意图列表
"""

import os
import sys
from typing import Dict, Any, Tuple

# 添加 src 目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify
from flask_cors import CORS

from intent_classifier import IntentClassifier, get_confidence_threshold
from routing_engine import RoutingEngine
from multi_modal_input import MultiModalInput
from llm_classifier import LLMClassifier

# 创建 Flask 应用
app = Flask(__name__)

# 配置 CORS
CORS(app, resources={
    r"/*": {
        "origins": "*",
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"]
    }
})

# 全局组件实例（延迟初始化）
_classifier = None
_routing_engine = None
_multimodal_input = None
_llm_classifier = None


def get_classifier() -> IntentClassifier:
    """获取或初始化意图分类器"""
    global _classifier
    if _classifier is None:
        _classifier = IntentClassifier()
        _classifier.train()
    return _classifier


def get_routing_engine() -> RoutingEngine:
    """获取或初始化路由引擎"""
    global _routing_engine
    if _routing_engine is None:
        _routing_engine = RoutingEngine()
        # 预加载路由规则
        _routing_engine._load_rules()
    return _routing_engine


def get_multimodal_input() -> MultiModalInput:
    """获取或初始化多模态输入处理器"""
    global _multimodal_input
    if _multimodal_input is None:
        _multimodal_input = MultiModalInput()
    return _multimodal_input


def get_llm_classifier() -> LLMClassifier:
    """获取或初始化 LLM 分类器"""
    global _llm_classifier
    if _llm_classifier is None:
        threshold = get_confidence_threshold()
        _llm_classifier = LLMClassifier(confidence_threshold=threshold)
    return _llm_classifier


@app.route("/health", methods=["GET"])
def health_check() -> Tuple[Dict[str, Any], int]:
    """
    健康检查接口

    Returns:
        JSON 响应，包含服务状态和组件初始化状态
    """
    try:
        # 检查各组件状态
        classifier_ok = False
        routing_ok = False
        multimodal_ok = False

        try:
            clf = get_classifier()
            classifier_ok = clf._is_trained
        except Exception:
            pass

        try:
            routing = get_routing_engine()
            routing_ok = routing._is_loaded
        except Exception:
            pass

        try:
            multimodal = get_multimodal_input()
            multimodal_ok = True
        except Exception:
            pass

        status = "healthy" if (classifier_ok and routing_ok and multimodal_ok) else "degraded"
        threshold = get_confidence_threshold()

        return jsonify({
            "status": status,
            "service": "internet-hospital-intent-router",
            "version": "1.0.0",
            "components": {
                "intent_classifier": "ok" if classifier_ok else "not_initialized",
                "routing_engine": "ok" if routing_ok else "not_initialized",
                "multimodal_input": "ok" if multimodal_ok else "error"
            },
            "config": {
                "confidence_threshold": threshold,
                "llm_fallback_enabled": True
            }
        }), 200 if status == "healthy" else 503

    except Exception as e:
        return jsonify({
            "status": "error",
            "error": str(e)
        }), 500


@app.route("/intents", methods=["GET"])
def get_intents() -> Tuple[Dict[str, Any], int]:
    """
    获取支持的意图列表

    Returns:
        JSON 响应，包含所有支持的意图类别
    """
    try:
        routing = get_routing_engine()
        intents = routing.get_all_intents()

        return jsonify({
            "success": True,
            "intents": intents,
            "count": len(intents)
        }), 200

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/classify", methods=["POST"])
def classify() -> Tuple[Dict[str, Any], int]:
    """
    意图分类接口

    接收多模态输入（文字/语音/图片），进行意图分类和路由

    请求格式（JSON）：
    {
        "text": "我想挂号",  // 文字输入
        // 或
        "voice": "<base64编码的音频数据>",  // 语音输入
        "voice_filename": "audio.wav",  // 语音文件名
        // 或
        "image": "<base64编码的图片数据>",  // 图片输入
        "image_filename": "image.png"  // 图片文件名
    }

    Returns:
        JSON 响应，包含分类结果和路由信息
    """
    try:
        # 解析请求数据
        data = request.get_json(silent=True) or {}

        # 同时支持 form-data 和 JSON
        if not data:
            data = request.form.to_dict()

        # 获取多模态输入处理器
        multimodal = get_multimodal_input()

        # 处理不同类型的输入
        processed_input = None
        input_modality = None

        # 1. 文字输入
        if "text" in data and data["text"]:
            processed_input = multimodal.receive_text(data["text"])
            input_modality = "text"

        # 2. 语音输入
        elif "voice" in data and data["voice"]:
            voice_data = data["voice"]
            voice_filename = data.get("voice_filename", "voice.wav")
            processed_input = multimodal.receive_voice(voice_data)
            input_modality = "voice"

        # 3. 图片输入
        elif "image" in data and data["image"]:
            image_data = data["image"]
            image_filename = data.get("image_filename", "image.png")
            processed_input = multimodal.receive_image(image_data)
            input_modality = "image"

        # 4. 文件上传（multipart/form-data）
        elif request.files:
            # 检查语音文件
            voice_file = request.files.get("voice")
            if voice_file:
                voice_data = voice_file.read()
                processed_input = multimodal.receive_voice(voice_data)
                input_modality = "voice"
            # 检查图片文件
            elif request.files.get("image"):
                image_file = request.files["image"]
                image_data = image_file.read()
                processed_input = multimodal.receive_image(image_data)
                input_modality = "image"
            else:
                return jsonify({
                    "success": False,
                    "error": "未提供有效的输入数据"
                }), 400
        else:
            return jsonify({
                "success": False,
                "error": "请提供 text、voice 或 image 输入"
            }), 400

        # 检查处理结果
        if processed_input is None or not processed_input.text:
            return jsonify({
                "success": False,
                "error": "无法处理输入或输入为空"
            }), 400

        # 获取分类器
        classifier = get_classifier()

        # 意图分类
        intent, confidence = classifier.predict(processed_input.text)

        # 检查是否需要 LLM 辅助
        llm_result = None
        llm_classifier = get_llm_classifier()

        if llm_classifier.should_use_llm(confidence):
            try:
                llm_result = llm_classifier.fallback_classify(
                    processed_input.text,
                    intent,
                    confidence
                )
                # 如果 LLM 结果有效，更新意图和置信度
                if llm_result and llm_result.intent:
                    intent = llm_result.intent
                    confidence = llm_result.confidence
            except Exception:
                # LLM 调用失败，保留原始结果
                pass

        # 路由
        routing_engine = get_routing_engine()
        route_result = routing_engine.route(intent, confidence, processed_input.text)

        # 获取所有服务节点
        all_route_results = routing_engine.route_all_nodes(intent, confidence, processed_input.text)
        all_service_nodes = [r.service_node.to_dict() for r in all_route_results]

        # 构建响应
        response = {
            "success": True,
            "input": {
                "modality": input_modality,
                "original_text": processed_input.text if input_modality == "text" else None,
                "is_mock": processed_input.is_mock,
                "confidence": processed_input.confidence
            },
            "classification": {
                "intent": intent,
                "confidence": confidence,
                "confidence_level": route_result.params.get("confidence_level", "unknown"),
                "llm_assisted": llm_result is not None,
                "llm_explanation": llm_result.explanation if llm_result else None
            },
            "routing": {
                "service_node": route_result.service_node.to_dict(),
                "service_nodes": all_service_nodes,
                "explanation": route_result.explanation,
                "params": route_result.params
            }
        }

        return jsonify(response), 200

    except ValueError as e:
        return jsonify({
            "success": False,
            "error": f"数据格式错误: {str(e)}"
        }), 400

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"处理失败: {str(e)}"
        }), 500


@app.route("/classify/batch", methods=["POST"])
def classify_batch() -> Tuple[Dict[str, Any], int]:
    """
    批量意图分类接口

    接收多条多模态输入，进行批量意图分类和路由

    请求格式（JSON）：
    {
        "inputs": [
            {"text": "我想挂号"},  // 文字输入
            // 或
            {"voice": "<base64编码的音频数据>", "voice_filename": "audio.wav"},
            // 或
            {"image": "<base64编码的图片数据>", "image_filename": "image.png"}
        ]
    }

    Returns:
        JSON 响应，包含批量分类结果数组
    """
    try:
        data = request.get_json(silent=True) or {}

        if "inputs" not in data or not isinstance(data["inputs"], list):
            return jsonify({
                "success": False,
                "error": "请提供 inputs 数组"
            }), 400

        inputs = data["inputs"]
        if len(inputs) == 0:
            return jsonify({
                "success": False,
                "error": "inputs 数组不能为空"
            }), 400

        if len(inputs) > 100:
            return jsonify({
                "success": False,
                "error": "单次批量请求最多支持 100 条输入"
            }), 400

        results = []
        errors = []

        for idx, item in enumerate(inputs):
            try:
                # 解析单条输入
                processed_input = None
                input_modality = None

                # 1. 文字输入
                if "text" in item and item["text"]:
                    processed_input = get_multimodal_input().receive_text(item["text"])
                    input_modality = "text"

                # 2. 语音输入
                elif "voice" in item and item["voice"]:
                    voice_data = item["voice"]
                    voice_filename = item.get("voice_filename", "voice.wav")
                    processed_input = get_multimodal_input().receive_voice(voice_data)
                    input_modality = "voice"

                # 3. 图片输入
                elif "image" in item and item["image"]:
                    image_data = item["image"]
                    image_filename = item.get("image_filename", "image.png")
                    processed_input = get_multimodal_input().receive_image(image_data)
                    input_modality = "image"

                else:
                    errors.append({
                        "index": idx,
                        "error": "未提供有效的输入数据"
                    })
                    results.append(None)
                    continue

                # 检查处理结果
                if processed_input is None or not processed_input.text:
                    errors.append({
                        "index": idx,
                        "error": "无法处理输入或输入为空"
                    })
                    results.append(None)
                    continue

                # 意图分类
                classifier = get_classifier()
                intent, confidence = classifier.predict(processed_input.text)

                # LLM 辅助
                llm_result = None
                llm_classifier = get_llm_classifier()

                if llm_classifier.should_use_llm(confidence):
                    try:
                        llm_result = llm_classifier.fallback_classify(
                            processed_input.text,
                            intent,
                            confidence
                        )
                        if llm_result and llm_result.intent:
                            intent = llm_result.intent
                            confidence = llm_result.confidence
                    except Exception:
                        pass

                # 路由
                routing_engine = get_routing_engine()
                route_result = routing_engine.route(intent, confidence, processed_input.text)
                all_route_results = routing_engine.route_all_nodes(intent, confidence, processed_input.text)
                all_service_nodes = [r.service_node.to_dict() for r in all_route_results]

                results.append({
                    "input": {
                        "modality": input_modality,
                        "original_text": processed_input.text if input_modality == "text" else None,
                        "is_mock": processed_input.is_mock
                    },
                    "classification": {
                        "intent": intent,
                        "confidence": confidence,
                        "confidence_level": route_result.params.get("confidence_level", "unknown"),
                        "llm_assisted": llm_result is not None,
                        "llm_explanation": llm_result.explanation if llm_result else None
                    },
                    "routing": {
                        "service_node": route_result.service_node.to_dict(),
                        "service_nodes": all_service_nodes,
                        "explanation": route_result.explanation,
                        "params": route_result.params
                    }
                })

            except Exception as e:
                errors.append({
                    "index": idx,
                    "error": str(e)
                })
                results.append(None)

        # 构建响应
        success_count = sum(1 for r in results if r is not None)

        return jsonify({
            "success": True,
            "total": len(inputs),
            "success_count": success_count,
            "error_count": len(errors),
            "results": results,
            "errors": errors if errors else None
        }), 200

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"批量处理失败: {str(e)}"
        }), 500


@app.route("/", methods=["GET"])
def index() -> Tuple[Dict[str, Any], int]:
    """
    根路径，返回服务信息
    """
    return jsonify({
        "service": "internet-hospital-intent-router",
        "version": "1.0.0",
        "description": "互联网医院多模态意图路由器 API",
        "endpoints": {
            "health": "GET /health",
            "intents": "GET /intents",
            "classify": "POST /classify"
        }
    }), 200


def main():
    """启动 API 服务"""
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    threshold = get_confidence_threshold()

    print("=" * 50)
    print("互联网医院多模态意图路由器 - API 服务")
    print("=" * 50)
    print(f"服务地址: http://0.0.0.0:{port}")
    print(f"调试模式: {debug}")
    print(f"置信度阈值: {threshold} (低于此值触发 LLM 辅助)")
    print("\n可用接口:")
    print("  GET  /          - 服务信息")
    print("  GET  /health    - 健康检查")
    print("  GET  /intents   - 获取支持的意图列表")
    print("  POST /classify  - 意图分类（支持 text/voice/image）")
    print("=" * 50)

    app.run(host="0.0.0.0", port=port, debug=debug)


if __name__ == "__main__":
    main()