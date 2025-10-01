# RUN Instructions

## Prerequisites

- Python 3.10.0
- Windows 11
- Tesseract OCR installed and added to PATH

## Tesseract Installation

1. Download from: https://github.com/UB-Mannheim/tesseract/wiki
2. Install to: C:\Program Files\Tesseract-OCR
3. Add to PATH: C:\Program Files\Tesseract-OCR
4. Verify: `tesseract --version`

## Setup

### Create and activate virtual environment
```bash
python -m venv env
env\Scripts\activate
```

### Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Set Groq API key

Create `.env` file in project root:
```
GROQ_API_KEY=your_api_key_here
```

Or set temporarily:
```bash
set GROQ_API_KEY=your_api_key_here
```

## Project Structure

```
churn-rag-assignment/
├── data/
│   ├── churn_dataset.csv
│   ├── docs/
│   │   ├── onboarding.md
│   │   ├── products.md
│   │   ├── refunds.md
│   │   ├── release_ocr.png
│   │   └── troubleshoot_ocr.png
│   └── rag_eval_questions.csv
├── part_a/
│   ├── analysis.ipynb
│   ├── plots/
│   └── INSIGHTS.md
├── agent/
│   ├── __init__.py
│   ├── config.py
│   ├── document_loader.py
│   ├── vector_store.py
│   ├── qa_agent.py
│   └── main.py
├── answers.json
├── eval_stub.py
├── requirements.txt
└── RUN.md
```

## Running Part A

Open and run all cells in `part_a/analysis.ipynb`

Outputs:
- part_a/plots/plot1_distribution.png
- part_a/plots/plot2_pr_curve.png
- part_a/plots/drift_analysis.png
- part_a/plots/feature_importance.png
- part_a/INSIGHTS.md

## Running Part B

```bash
python -m agent.main
```

This will:
1. Load all markdown files and OCR process images
2. Build FAISS vector index
3. Answer questions using Groq LLM
4. Save results to answers.json

## Validation

```bash
python eval_stub.py answers.json
```

Expected output: Score 6/6

## Configuration

Edit `agent/config.py` to change:
- GROQ_MODEL (default: llama-3.3-70b-versatile)
- CHUNK_SIZE (default: 512)
- TOP_K_RETRIEVAL (default: 3)

## Troubleshooting

### Tesseract not found
Set path manually in `agent/document_loader.py`:
```python
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

### Groq API errors
- Verify API key is correct
- Check rate limits (free tier: 30 requests/minute)

