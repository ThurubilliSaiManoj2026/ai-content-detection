# AI Content Detection Platform

A production-ready, full-stack platform for probabilistic detection of AI-generated content across text, images, and videos. Built with transparency about limitations and uncertainties.

## 🎯 Features

- **Text Detection**: Combines perplexity scoring, stylometric analysis, and transformer-based classification
- **Image Detection**: CNN-based classification with metadata and artifact analysis
- **Video Detection**: Frame-by-frame analysis with temporal consistency checking
- **Real-time Processing**: Live progress tracking and result visualization
- **Probabilistic Scores**: Honest confidence levels with clear disclaimers
- **Production Ready**: Scalable architecture with Docker support and deployment guides

## 🏗️ Architecture

```
Frontend (React + TypeScript)
        ↓ HTTP/REST API
Backend (FastAPI + Python)
        ↓
Detection Services
    ├── Text Detector (GPT-2 + BERT + Stylometry)
    ├── Image Detector (ResNet50 + Metadata + Artifacts)
    └── Video Detector (Frame Analysis + Temporal)
        ↓
Pre-trained Models (PyTorch)
```

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed system design.

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Installation](#installation)
3. [Project Structure](#project-structure)
4. [Usage](#usage)
5. [Training Models](#training-models)
6. [Deployment](#deployment)
7. [API Documentation](#api-documentation)
8. [Limitations](#limitations)
9. [Contributing](#contributing)
10. [License](#license)

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Node.js 16+
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Run with Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/your-org/ai-detector.git
cd ai-detector

# Start all services
docker-compose up -d

# Access the application
# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### Manual Setup

**Backend:**

```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

**Frontend:**

```bash
cd frontend
npm install
npm run dev
```

## 📦 Installation

### Backend Setup

1. **Create virtual environment:**
   ```bash
   cd backend
   python -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download pre-trained models:**
   ```bash
   # Models will be auto-downloaded on first run
   # Or manually download:
   python scripts/download_models.py
   ```

4. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env with your settings
   ```

5. **Run server:**
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

### Frontend Setup

1. **Install dependencies:**
   ```bash
   cd frontend
   npm install
   ```

2. **Configure API endpoint:**
   ```bash
   # Create .env file
   echo "VITE_API_URL=http://localhost:8000" > .env
   ```

3. **Run development server:**
   ```bash
   npm run dev
   ```

4. **Build for production:**
   ```bash
   npm run build
   ```

## 📁 Project Structure

```
ai-detector/
├── frontend/                  # React frontend
│   ├── src/
│   │   ├── App.tsx           # Main application component
│   │   ├── components/       # React components
│   │   ├── services/         # API clients
│   │   └── types/            # TypeScript definitions
│   ├── package.json
│   └── vite.config.ts
│
├── backend/                   # FastAPI backend
│   ├── main.py               # Application entry point
│   ├── config.py             # Configuration settings
│   ├── routers/              # API route handlers
│   ├── services/             # Detection services
│   │   ├── text_detector.py
│   │   ├── image_detector.py
│   │   └── video_detector.py
│   ├── models/               # Model definitions
│   ├── utils/                # Utility functions
│   │   ├── preprocessing.py
│   │   └── validation.py
│   └── requirements.txt
│
├── models/                    # Trained model weights
│   ├── text_classifier.pt
│   ├── image_classifier.pt
│   └── README.md
│
├── training/                  # Training scripts and guides
│   ├── TRAINING_GUIDE.md
│   ├── train_text.py
│   ├── train_image.py
│   ├── train_video.py
│   └── evaluate.py
│
├── deployment/                # Deployment configurations
│   ├── DEPLOYMENT_GUIDE.md
│   ├── docker-compose.yml
│   ├── Dockerfile.backend
│   ├── Dockerfile.frontend
│   └── kubernetes/
│
├── docs/                      # Documentation
│   ├── ARCHITECTURE.md
│   ├── API_REFERENCE.md
│   └── LIMITATIONS.md
│
├── tests/                     # Test suites
│   ├── test_text_detector.py
│   ├── test_image_detector.py
│   └── test_api.py
│
└── README.md                  # This file
```

## 💻 Usage

### Web Interface

1. **Upload a file:**
   - Drag and drop or click to browse
   - Supported formats: .txt, .docx, .jpg, .png, .mp4, .avi

2. **Analyze:**
   - Click "Analyze Content"
   - Monitor real-time progress

3. **Review results:**
   - Overall confidence score (0-100%)
   - Segment-level breakdown (for text)
   - Frame-level analysis (for video)
   - Confidence label with limitations disclaimer

### API Usage

**Text Detection:**

```python
import requests

url = "http://localhost:8000/api/v1/detect/text"
files = {"file": open("document.txt", "rb")}

response = requests.post(url, files=files)
result = response.json()

print(f"AI Score: {result['overall_score']:.2%}")
print(f"Confidence: {result['confidence']}")
```

**Image Detection:**

```python
url = "http://localhost:8000/api/v1/detect/image"
files = {"file": open("image.jpg", "rb")}

response = requests.post(url, files=files)
result = response.json()

print(f"AI Score: {result['overall_score']:.2%}")
print(f"Has Metadata: {result['metadata']['has_metadata']}")
```

**Video Detection:**

```python
url = "http://localhost:8000/api/v1/detect/video"
files = {"file": open("video.mp4", "rb")}

response = requests.post(url, files=files)
result = response.json()

print(f"AI Score: {result['overall_score']:.2%}")
print(f"Analyzed {len(result['frames'])} frames")
```

See [API_REFERENCE.md](docs/API_REFERENCE.md) for complete API documentation.

## 🎓 Training Models

### Data Collection

Collect balanced datasets of human and AI-generated content:

```python
# See training/TRAINING_GUIDE.md for complete instructions

from training.data_collection import TextDataCollector

collector = TextDataCollector()

# Generate AI samples
ai_samples = collector.generate_ai_samples(prompts, num_samples=10000)

# Collect human samples
human_samples = collector.collect_human_samples(sources)
```

### Model Training

**Train Text Detector:**

```bash
cd training
python train_text.py \
    --train_data data/text/train.json \
    --val_data data/text/val.json \
    --epochs 5 \
    --batch_size 32 \
    --output_dir models/
```

**Train Image Detector:**

```bash
python train_image.py \
    --train_dir data/images/train \
    --val_dir data/images/val \
    --epochs 20 \
    --batch_size 64 \
    --output_dir models/
```

### Evaluation

```bash
python evaluate.py \
    --model_path models/text_classifier.pt \
    --test_data data/text/test.json \
    --output_dir results/
```

See [TRAINING_GUIDE.md](training/TRAINING_GUIDE.md) for detailed instructions on:
- Data collection strategies
- Preprocessing pipelines
- Model architectures
- Avoiding overfitting
- Performance metrics
- Limitations understanding

## 🚢 Deployment

### Docker Deployment

```bash
# Build and run all services
docker-compose up -d

# View logs
docker-compose logs -f backend

# Scale backend
docker-compose up -d --scale backend=3
```

### Cloud Deployment

**AWS:**
```bash
# Deploy using Terraform
cd deployment/terraform
terraform init
terraform apply
```

**Google Cloud:**
```bash
# Deploy to Cloud Run
gcloud run deploy ai-detector \
    --source backend/ \
    --platform managed \
    --region us-central1
```

**Kubernetes:**
```bash
# Deploy to Kubernetes cluster
kubectl apply -f deployment/kubernetes/
```

See [DEPLOYMENT_GUIDE.md](deployment/DEPLOYMENT_GUIDE.md) for:
- Production setup
- Scaling strategies
- Monitoring and logging
- Security best practices
- Performance optimization

## 📖 API Documentation

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/detect/text` | POST | Analyze text for AI generation |
| `/api/v1/detect/image` | POST | Analyze image for AI generation |
| `/api/v1/detect/video` | POST | Analyze video for AI generation |
| `/api/v1/health` | GET | Health check |
| `/docs` | GET | Interactive API documentation |

### Response Format

```json
{
  "overall_score": 0.72,
  "confidence": "Likely AI-Generated",
  "segments": [
    {
      "id": 0,
      "text": "First paragraph...",
      "score": 0.68
    }
  ],
  "metadata": {
    "processing_time": 2.34,
    "model_version": "text-v1.0",
    "num_paragraphs": 5
  }
}
```

## ⚠️ Limitations

### Technical Limitations

1. **Not 100% Accurate**: AI detection is probabilistic, not deterministic
2. **False Positives**: Human content may be flagged as AI
3. **False Negatives**: AI content may appear human-like
4. **Model Dependent**: Accuracy varies by AI model and content type
5. **Domain Shift**: Performance degrades on unseen AI models
6. **Adversarial Vulnerability**: Can be bypassed by sophisticated techniques

### Ethical Considerations

- **Not Legal Evidence**: Should not be sole basis for formal accusations
- **Requires Human Judgment**: Always apply contextual review
- **Potential for Misuse**: Don't use for discrimination or unfair treatment
- **Privacy Concerns**: Handle user data responsibly
- **Transparency**: Always disclose use of AI detection

### Best Practices

✅ **Do:**
- Use as ONE input in decision-making
- Require human review of results
- Understand confidence intervals
- Monitor for bias and drift
- Update models regularly

❌ **Don't:**
- Claim 100% accuracy
- Use as sole evidence
- Apply without context
- Ignore edge cases
- Forget about false positives/negatives

See [LIMITATIONS.md](docs/LIMITATIONS.md) for detailed discussion.

## 🧪 Testing

```bash
# Backend tests
cd backend
pytest tests/ -v

# Frontend tests
cd frontend
npm run test

# Integration tests
pytest tests/integration/ -v

# Load testing
locust -f tests/load_test.py
```

## 📊 Performance Metrics

Expected performance on balanced test sets:

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Text | 85-92% | 83-90% | 87-93% | 85-91% |
| Image | 88-94% | 86-92% | 89-95% | 87-93% |
| Video | 82-89% | 80-87% | 84-90% | 82-88% |

*Note: Real-world performance typically 5-10% lower due to distribution shift*

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Fork and clone
git clone https://github.com/your-username/ai-detector.git
cd ai-detector

# Create feature branch
git checkout -b feature/your-feature

# Install pre-commit hooks
pre-commit install

# Make changes and test
pytest tests/

# Submit pull request
```

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- Built with [FastAPI](https://fastapi.tiangolo.com/), [React](https://react.dev/), and [PyTorch](https://pytorch.org/)
- Pre-trained models from [Hugging Face](https://huggingface.co/)
- Inspired by research on AI-generated content detection

## 📞 Support

- **Documentation**: [docs/](docs/)
- **Issues**: [GitHub Issues](https://github.com/your-org/ai-detector/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-org/ai-detector/discussions)
- **Email**: support@aidetector.com

## 🗺️ Roadmap

- [ ] Audio detection (AI-generated voices)
- [ ] Multi-language support
- [ ] Real-time streaming analysis
- [ ] Explainability features (LIME/SHAP)
- [ ] Fine-tuning interface
- [ ] Batch processing API
- [ ] Mobile applications
- [ ] Browser extension

## ⚡ Quick Links

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Training Guide](training/TRAINING_GUIDE.md)
- [Deployment Guide](deployment/DEPLOYMENT_GUIDE.md)
- [API Reference](docs/API_REFERENCE.md)
- [Limitations & Ethics](docs/LIMITATIONS.md)

---

**Remember**: AI detection is a tool to inform decisions, not make them. Always apply human judgment, consider context, and maintain ethical standards.

Built with ❤️ for transparency and responsible AI use.
