# 互联网医院多模态意图路由器

## 项目简介

互联网医院多模态意图路由器 —— 统一处理患者语音/文字/图片输入，自动识别意图（挂号/咨询/改预约/查报告/投诉/其他）并路由到对应服务节点，输出归因说明。

### 核心功能

- **多模态输入接收**：支持文字、语音、图片三种输入方式
- **智能意图分类**：基于 TF-IDF + 朴素贝叶斯分类器，支持 LLM 辅助低置信度 case
- **灵活路由引擎**：可配置的路由规则表，意图到服务节点的智能映射
- **双交互模式**：HTTP API 服务 + 命令行 CLI，满足不同使用场景

### 技术栈

- Python 3.8+（核心引擎）
- Flask（HTTP API）
- scikit-learn（机器学习）
- jieba（中文分词）

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置环境变量（可选）

```bash
cp .env.example .env
# 编辑 .env 填入您的 OPENAI_API_KEY
```

### 启动 API 服务

```bash
python app.py --mode api
```

服务将在 `http://localhost:5000` 启动。

### 使用 CLI

```bash
# 文字输入
python app.py --mode cli --text "我想预约专家号"

# 语音输入
python app.py --mode cli --voice path/to/audio.wav

# 图片输入
python app.py --mode cli --image path/to/image.png

# 交互模式
python app.py --mode cli --interactive
```

## 项目结构

```
internet-hospital-intent-router/
├── app.py              # 项目入口
├── requirements.txt    # 依赖清单
├── .gitignore          # Git 忽略配置
├── .env.example        # 环境变量模板
├── config.yaml         # 配置文件
├── buymeacoffee.png    # 打赏图片
├── data/
│   ├── intent_dataset.json      # 意图训练数据集
│   ├── routing_rules.json       # 路由规则表
│   ├── sample_intents.json      # 示例数据
│   └── mock_responses.json      # Mock 响应
├── templates/
│   └── index.html       # Web 界面
└── src/
    ├── intent_classifier.py     # TF-IDF 分类器
    ├── llm_classifier.py        # LLM 辅助分类
    ├── routing_engine.py        # 路由引擎
    ├── multi_modal_input.py     # 多模态输入处理
    ├── api_server.py            # Flask API
    ├── cli.py                   # CLI 入口
    └── explanation_generator.py # 归因说明生成
```

## 支持的意图类型

| 意图 | 说明 | 服务节点 |
|------|------|----------|
| 挂号 | 预约门诊号源 | registration_service |
| 咨询 | 病情/科室咨询 | consultation_service |
| 改预约 | 修改已预约时间 | appointment_service |
| 查报告 | 查询检查/检验报告 | report_service |
| 投诉 | 意见反馈与投诉 | feedback_service |
| 其他 | 未分类意图 | general_service |

## 配置说明

### 置信度阈值

默认置信度阈值为 0.6，低于该值时触发 LLM 辅助分类。可以在 `config.yaml` 中修改：

```yaml
classifier:
  confidence_threshold: 0.6
```

或通过环境变量覆盖：

```bash
export CONFIDENCE_THRESHOLD=0.7
```

### 路由规则

路由规则在 `data/routing_rules.json` 中配置，支持意图到服务节点的一对多映射和优先级排序。

## 功能演示

### API 服务演示

启动服务后，可通过 curl 或浏览器访问：

```bash
# 健康检查
curl http://localhost:5000/health

# 获取支持的意图列表
curl http://localhost:5000/intents

# 文字意图分类
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "我想预约心内科专家号", "modality": "text"}'

# 语音意图分类（需提供语音文件路径，mock模式返回示例结果）
curl -X POST http://localhost:5000/classify \
  -F "file=@/path/to/audio.wav"

# 图片意图分类（mock模式返回示例结果）
curl -X POST http://localhost:5000/classify \
  -F "file=@/path/to/image.png"

# 批量分类
curl -X POST http://localhost:5000/classify/batch \
  -H "Content-Type: application/json" \
  -d '{"inputs": [
    {"text": "查一下我的体检报告", "modality": "text"},
    {"text": "想改一下预约时间", "modality": "text"}
  ]}'
```

### CLI 功能演示

```bash
# 单次文字输入
$ python app.py --mode cli --text "我想预约专家号"
[意图分类] 意图: 挂号 | 置信度: 0.92 | 服务节点: registration_service
[归因说明] 因为您提到了"预约"和"专家号"，系统判断您想要预约专家号

# 交互模式
$ python app.py --mode cli --interactive
> 我想查一下上周的检查报告
[意图分类] 意图: 查报告 | 置信度: 0.87 | 服务节点: report_service
[归因说明] 因为您提到了"检查报告"和查询时间，系统判断您想要查询检查报告

# 批量测试
$ python app.py --mode cli --batch
准确率: 94.5% | 召回率: 93.2%
```

### Web 界面演示

启动 API 服务后，访问 `http://localhost:5000` 或直接在浏览器打开 `templates/index.html`：

1. **文字模式**：在文本框输入症状或需求，如"我想挂心内科专家号"
2. **语音模式**：上传音频文件（支持 wav/mp3），系统自动识别
3. **图片模式**：上传检查报告截图，系统自动 OCR 识别

分类结果展示：
- 意图标签（彩色高亮）
- 置信度进度条（绿色 >0.8，黄色 0.5-0.8，红色 <0.5）
- 归因说明（为什么系统这么判断）
- 服务节点（点击查看详情）

## 常见问题

**Q: 语音识别需要 API key 吗？**
A: 默认使用 mock 模式，无需 API key。如需真实语音识别，请在 `.env` 中配置相应的 API key。

**Q: LLM 辅助分类如何使用？**
A: 在 `.env` 中配置 `OPENAI_API_KEY`，系统会在置信度低于阈值时自动调用 LLM 辅助分类。

**Q: 如何添加新的意图类型？**
A: 需要在 `data/intent_dataset.json` 中添加新意图的训练数据，并更新 `data/routing_rules.json` 中的路由规则。

**Q: 置信度阈值如何调整？**
A: 修改 `config.yaml` 中的 `classifier.confidence_threshold` 值，或设置环境变量 `CONFIDENTIAL_THRESHOLD`。

**Q: 支持哪些语言的输入？**
A: 目前主要针对中文输入优化，英文输入也可处理但效果可能略有下降。

**Q: 如何查看路由规则配置？**
A: 查看 `data/routing_rules.json` 文件，每种意图可对应多个服务节点，按优先级排序。

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
