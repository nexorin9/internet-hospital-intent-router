# Internet Hospital Multimodal Intent Router

## Project Overview

Internet Hospital Multimodal Intent Router — unified processing of patient voice/text/image input, automatically identifying intent (registration/consultation/reschedule/report lookup/complaint/other) and routing to corresponding service nodes, with attribution explanations.

### Core Features

- **Multimodal Input Support**: Accepts text, voice, and image inputs
- **Smart Intent Classification**: Based on TF-IDF + Naive Bayes classifier, with LLM assistance for low-confidence cases
- **Flexible Routing Engine**: Configurable routing rule table, intelligent mapping from intent to service nodes
- **Dual Interaction Modes**: HTTP API service + CLI, meeting different usage scenarios

### Tech Stack

- Python 3.8+ (core engine)
- Flask (HTTP API)
- scikit-learn (machine learning)
- jieba (Chinese word segmentation)

## Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables (Optional)

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Start API Service

```bash
python app.py --mode api
```

Service will start at `http://localhost:5000`.

### Use CLI

```bash
# Text input
python app.py --mode cli --text "我想预约专家号"

# Voice input
python app.py --mode cli --voice path/to/audio.wav

# Image input
python app.py --mode cli --image path/to/image.png

# Interactive mode
python app.py --mode cli --interactive
```

## Project Structure

```
internet-hospital-intent-router/
├── app.py              # Project entry point
├── requirements.txt    # Dependencies
├── .gitignore          # Git ignore config
├── .env.example        # Environment variable template
├── config.yaml         # Configuration file
├── buymeacoffee.png    # Donation image
├── data/
│   ├── intent_dataset.json      # Intent training dataset
│   ├── routing_rules.json       # Routing rules table
│   ├── sample_intents.json      # Sample data
│   └── mock_responses.json      # Mock responses
├── templates/
│   └── index.html       # Web interface
└── src/
    ├── intent_classifier.py     # TF-IDF classifier
    ├── llm_classifier.py        # LLM-assisted classifier
    ├── routing_engine.py        # Routing engine
    ├── multi_modal_input.py     # Multimodal input processing
    ├── api_server.py            # Flask API
    ├── cli.py                   # CLI entry
    └── explanation_generator.py # Attribution explanation generator
```

## Supported Intent Types

| Intent | Description | Service Node |
|--------|-------------|--------------|
| 挂号 | Outpatient appointment booking | registration_service |
| 咨询 | Condition/department consultation | consultation_service |
| 改预约 | Reschedule existing appointment | appointment_service |
| 查报告 | Query inspection/lab reports | report_service |
| 投诉 | Feedback and complaints | feedback_service |
| 其他 | Uncategorized intent | general_service |

## Configuration

### Confidence Threshold

Default confidence threshold is 0.6. When below this value, LLM-assisted classification is triggered. Modify in `config.yaml`:

```yaml
classifier:
  confidence_threshold: 0.6
```

Or override via environment variable:

```bash
export CONFIDENCE_THRESHOLD=0.7
```

### Routing Rules

Routing rules are configured in `data/routing_rules.json`, supporting one-to-many mapping from intent to service nodes with priority ordering.

## Feature Demo

### API Service Demo

After starting the service, access via curl or browser:

```bash
# Health check
curl http://localhost:5000/health

# Get supported intent list
curl http://localhost:5000/intents

# Text intent classification
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "我想预约心内科专家号", "modality": "text"}'

# Voice intent classification (requires audio file path, mock mode returns sample result)
curl -X POST http://localhost:5000/classify \
  -F "file=@/path/to/audio.wav"

# Image intent classification (mock mode returns sample result)
curl -X POST http://localhost:5000/classify \
  -F "file=@/path/to/image.png"

# Batch classification
curl -X POST http://localhost:5000/classify/batch \
  -H "Content-Type: application/json" \
  -d '{"inputs": [
    {"text": "查一下我的体检报告", "modality": "text"},
    {"text": "想改一下预约时间", "modality": "text"}
  ]}'
```

### CLI Demo

```bash
# Single text input
$ python app.py --mode cli --text "我想预约专家号"
[Intent Classification] Intent: 挂号 | Confidence: 0.92 | Service Node: registration_service
[Attribution] Because you mentioned "预约" and "专家号", the system determined you want to book an expert appointment

# Interactive mode
$ python app.py --mode cli --interactive
> 我想查一下上周的检查报告
[Intent Classification] Intent: 查报告 | Confidence: 0.87 | Service Node: report_service
[Attribution] Because you mentioned "检查报告" and query time, the system determined you want to query inspection reports

# Batch test
$ python app.py --mode cli --batch
Accuracy: 94.5% | Recall: 93.2%
```

### Web Interface Demo

After starting the API service, access `http://localhost:5000` or open `templates/index.html` directly in browser:

1. **Text Mode**: Enter symptoms or requests in the text box, e.g., "我想挂心内科专家号"
2. **Voice Mode**: Upload audio file (supports wav/mp3), system recognizes automatically
3. **Image Mode**: Upload inspection report screenshot, system performs OCR

Classification result display:
- Intent label (color highlighted)
- Confidence progress bar (green >0.8, yellow 0.5-0.8, red <0.5)
- Attribution explanation (why the system made this judgment)
- Service node (click for details)

## FAQ

**Q: Does voice recognition require an API key?**
A: Mock mode is used by default, no API key needed. To enable real voice recognition, configure the corresponding API key in `.env`.

**Q: How does LLM-assisted classification work?**
A: Configure `OPENAI_API_KEY` in `.env`, and the system will automatically call LLM for assisted classification when confidence is below the threshold.

**Q: How to add new intent types?**
A: Add training data for the new intent in `data/intent_dataset.json`, and update routing rules in `data/routing_rules.json`.

**Q: How to adjust the confidence threshold?**
A: Modify `classifier.confidence_threshold` in `config.yaml`, or set environment variable `CONFIDENTIAL_THRESHOLD`.

**Q: What languages are supported?**
A: Currently optimized for Chinese input; English input can also be processed but with slightly reduced effectiveness.

**Q: How to view routing rule configuration?**
A: Check the `data/routing_rules.json` file. Each intent can correspond to multiple service nodes, ordered by priority.

## License

MIT License
