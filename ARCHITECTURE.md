# AI Content Detection Platform - System Architecture

## Overview

This platform provides probabilistic detection of AI-generated content across text, images, and videos. The system is designed to be honest about uncertainties and limitations while providing actionable confidence scores.

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                              │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  React Frontend (Port 3000)                              │   │
│  │  - File Upload Interface                                 │   │
│  │  - Real-time Progress Tracking                          │   │
│  │  - Results Visualization                                │   │
│  │  - Confidence Score Display                             │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ▼ HTTP/REST API
┌─────────────────────────────────────────────────────────────────┐
│                     API GATEWAY LAYER                            │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  FastAPI Backend (Port 8000)                            │   │
│  │  - Request Validation                                    │   │
│  │  - File Upload Handling                                 │   │
│  │  - Task Queue Management                                │   │
│  │  - Response Formatting                                  │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  PROCESSING LAYER                                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐     │
│  │   Text      │  │   Image     │  │   Video             │     │
│  │  Detector   │  │  Detector   │  │   Detector          │     │
│  │             │  │             │  │                     │     │
│  │ • Perplexity│  │ • CNN       │  │ • Frame Sampling    │     │
│  │ • Stylometry│  │ • Transform.│  │ • Temporal Analysis │     │
│  │ • Classifier│  │ • Metadata  │  │ • Aggregation       │     │
│  └─────────────┘  └─────────────┘  └─────────────────────┘     │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     MODEL LAYER                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Pre-trained Models                                      │   │
│  │  - DistilBERT (text features)                           │   │
│  │  - ResNet50/EfficientNet (image classification)         │   │
│  │  - Custom trained classifiers                           │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STORAGE LAYER                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐      │
│  │  Temporary   │  │   Model      │  │   Results        │      │
│  │   Files      │  │  Weights     │  │   Cache          │      │
│  │  (uploads)   │  │  (.pt/.h5)   │  │  (optional)      │      │
│  └──────────────┘  └──────────────┘  └──────────────────┘      │
└─────────────────────────────────────────────────────────────────┘
```

## Component Architecture

### 1. Frontend (React)

**Technology Stack:**
- React 18+ with TypeScript
- TailwindCSS for styling
- Framer Motion for animations
- Recharts for visualizations
- Axios for API calls

**Key Components:**
```
src/
├── components/
│   ├── FileUpload.tsx       # Drag-drop upload interface
│   ├── ProgressTracker.tsx  # Real-time progress display
│   ├── ResultsDisplay.tsx   # Main results view
│   ├── TextHeatmap.tsx      # Paragraph-level visualization
│   ├── ImageAnalysis.tsx    # Image detection results
│   ├── VideoTimeline.tsx    # Frame-by-frame video results
│   └── DisclaimerBanner.tsx # Limitations notice
├── hooks/
│   ├── useFileUpload.ts     # File handling logic
│   └── usePolling.ts        # Result polling
├── services/
│   └── api.ts               # API client
└── types/
    └── index.ts             # TypeScript definitions
```

**Design Principles:**
- Clean, professional interface with clear data visualization
- Real-time feedback during processing
- Prominent disclaimers about limitations
- Accessible color schemes for confidence scores

### 2. Backend (FastAPI)

**Technology Stack:**
- FastAPI (async Python web framework)
- Pydantic for data validation
- Celery for async task processing (optional)
- PyTorch for model inference
- OpenCV for video processing

**API Structure:**
```
backend/
├── main.py                  # FastAPI application entry
├── routers/
│   ├── text.py             # Text detection endpoints
│   ├── image.py            # Image detection endpoints
│   └── video.py            # Video detection endpoints
├── services/
│   ├── text_detector.py    # Text analysis service
│   ├── image_detector.py   # Image analysis service
│   └── video_detector.py   # Video analysis service
├── models/
│   ├── text_model.py       # Text detection models
│   ├── image_model.py      # Image detection models
│   └── video_model.py      # Video detection aggregation
├── utils/
│   ├── preprocessing.py    # Data preprocessing
│   ├── postprocessing.py   # Result formatting
│   └── validation.py       # Input validation
└── config.py               # Configuration management
```

**Key Endpoints:**
```
POST /api/v1/detect/text
POST /api/v1/detect/image
POST /api/v1/detect/video
GET  /api/v1/status/{task_id}
GET  /api/v1/results/{task_id}
GET  /api/v1/health
```

### 3. Detection Models

#### Text Detection Pipeline
```
Input Text
    ↓
1. Preprocessing
   - Tokenization
   - Paragraph segmentation
   ↓
2. Feature Extraction
   - Perplexity calculation (GPT-2 based)
   - Stylometric features (word length, punctuation, etc.)
   - BERT embeddings
   ↓
3. Classification
   - Ensemble of classifiers
   - Per-paragraph scores
   ↓
4. Aggregation
   - Document-level score
   - Confidence intervals
```

#### Image Detection Pipeline
```
Input Image
    ↓
1. Preprocessing
   - Resize, normalize
   - Metadata extraction
   ↓
2. Feature Extraction
   - CNN features (ResNet50/EfficientNet)
   - EXIF analysis
   - Artifact detection
   ↓
3. Classification
   - Binary classifier (real vs AI)
   - Confidence score
   ↓
4. Post-processing
   - Calibrated probabilities
   - Visual explanation (optional)
```

#### Video Detection Pipeline
```
Input Video
    ↓
1. Frame Sampling
   - Extract keyframes (1 fps or adaptive)
   ↓
2. Per-frame Analysis
   - Run image detector on each frame
   ↓
3. Temporal Analysis
   - Consistency checks
   - Transition smoothness
   ↓
4. Aggregation
   - Weighted average
   - Confidence bands
```

## Data Flow

### Upload and Processing Flow
```
1. User uploads file → Frontend validates → Sends to backend
2. Backend receives → Stores temporarily → Returns task_id
3. Frontend polls status → Backend processes → Updates progress
4. Processing complete → Results cached → Frontend retrieves
5. Display results → User can download → Temporary files cleaned
```

### Processing Stages
```
┌─────────────┐
│   Upload    │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Validation │ ← File type, size, format checks
└──────┬──────┘
       │
       ▼
┌─────────────┐
│Preprocessing│ ← Format conversion, normalization
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Detection  │ ← Model inference
└──────┬──────┘
       │
       ▼
┌─────────────┐
│Aggregation  │ ← Combine scores, calibrate
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   Results   │ ← Format response with disclaimers
└─────────────┘
```

## Model Training Architecture

### Training Pipeline
```
Data Collection
    ↓
    ├── Human-created content
    │   - Web scraping (with permissions)
    │   - Public datasets
    │   - User contributions
    │
    └── AI-generated content
        - Multiple AI models (GPT, Claude, Stable Diffusion, etc.)
        - Various generation parameters
        - Different prompts/seeds
    ↓
Data Preprocessing
    ├── Cleaning and filtering
    ├── Format standardization
    ├── Quality control
    └── Balanced sampling
    ↓
Feature Engineering
    ├── Text: perplexity, n-grams, embeddings
    ├── Image: CNN features, frequency analysis
    └── Augmentation (text paraphrasing, image transforms)
    ↓
Model Training
    ├── Train/validation/test split (70/15/15)
    ├── Cross-validation
    ├── Hyperparameter tuning
    └── Ensemble methods
    ↓
Evaluation
    ├── Accuracy, precision, recall
    ├── ROC curves, AUC
    ├── Confusion matrices
    └── Failure analysis
    ↓
Deployment
    ├── Model quantization (optional)
    ├── API integration
    └── Monitoring setup
```

### Dataset Requirements

**Text Detection:**
- 50,000+ human-written samples (news, essays, social media)
- 50,000+ AI-generated samples (various models)
- Diverse domains and writing styles
- Labeled at document and paragraph level

**Image Detection:**
- 100,000+ real images (diverse subjects, cameras)
- 100,000+ AI-generated images (Stable Diffusion, DALL-E, Midjourney)
- Multiple resolutions and formats
- Metadata preservation

**Video Detection:**
- 5,000+ real videos (various sources)
- 5,000+ AI-generated/deepfake videos
- Different frame rates and resolutions

## Scaling Considerations

### Horizontal Scaling
```
Load Balancer (nginx)
    ↓
    ├── API Server 1 ─┐
    ├── API Server 2 ─┤─→ Shared Model Storage
    └── API Server 3 ─┘
         ↓
    Task Queue (Redis/Celery)
         ↓
    ├── Worker 1 (GPU)
    ├── Worker 2 (GPU)
    └── Worker 3 (GPU)
```

### Performance Optimization
- **Model Optimization:** TorchScript, ONNX, quantization
- **Caching:** Redis for frequent queries
- **Batching:** Process multiple requests together
- **CDN:** Serve static assets from edge locations
- **Database:** PostgreSQL for result persistence (optional)

## Security Considerations

1. **Input Validation:** Strict file type/size limits
2. **Rate Limiting:** Prevent abuse (e.g., 10 requests/minute/user)
3. **Sandboxing:** Isolate file processing
4. **HTTPS:** Encrypt all data in transit
5. **Temporary Storage:** Auto-delete uploaded files after processing
6. **API Authentication:** JWT tokens for production (optional)

## Limitations and Disclaimers

### Technical Limitations (Built into UI)
1. **Not 100% Accurate:** AI detection is probabilistic, not deterministic
2. **Evolving Models:** New AI models may bypass detection
3. **False Positives:** Human text may be flagged as AI
4. **False Negatives:** AI text may appear human-like
5. **Context Dependent:** Accuracy varies by domain/style
6. **Training Data Bias:** Limited to training distribution

### Ethical Considerations
- Results should inform, not dictate decisions
- Not suitable as sole evidence in formal proceedings
- Requires human review and contextual judgment
- Transparency about confidence levels

## Deployment Architecture

### Development
```
localhost:3000 → Frontend (React Dev Server)
localhost:8000 → Backend (uvicorn --reload)
```

### Production
```
CloudFlare/Nginx → Load Balancer
    ↓
    ├── Docker Container: Frontend (nginx)
    └── Docker Container: Backend (gunicorn + uvicorn workers)
         ↓
         GPU Instance (for model inference)
```

### Infrastructure Options
- **Cloud:** AWS, GCP, Azure
- **GPU:** NVIDIA T4/V100 for inference
- **Storage:** S3/Cloud Storage for models
- **Monitoring:** Prometheus + Grafana
- **Logging:** ELK stack or cloud-native solutions

## Technology Decisions

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Frontend | React + TypeScript | Strong ecosystem, type safety |
| Backend | FastAPI | Async support, automatic docs, fast |
| ML Framework | PyTorch | Flexibility, research compatibility |
| Image Processing | OpenCV | Industry standard, comprehensive |
| Text Models | Transformers | State-of-art NLP |
| API Docs | OpenAPI (Swagger) | Auto-generated from FastAPI |
| Containerization | Docker | Reproducibility, easy deployment |

## Future Enhancements

1. **Audio Detection:** Detect AI-generated voices
2. **Multimodal Analysis:** Combine signals across modalities
3. **Explainability:** LIME/SHAP for model interpretability
4. **Fine-tuning:** Domain-specific model adaptation
5. **Real-time Processing:** WebSocket for live detection
6. **Batch Processing:** Handle multiple files simultaneously
7. **API Versioning:** Support multiple model versions
8. **User Accounts:** Save history, preferences
9. **A/B Testing:** Compare model performance
10. **Feedback Loop:** Learn from user corrections

## Metrics and Monitoring

### Key Performance Indicators
- **Accuracy:** Overall correct predictions
- **Precision:** True positives / (True positives + False positives)
- **Recall:** True positives / (True positives + False negatives)
- **F1 Score:** Harmonic mean of precision and recall
- **AUC-ROC:** Area under receiver operating curve
- **Inference Time:** Average processing time
- **Throughput:** Requests per second

### Monitoring Dashboards
- Request volume and latency
- Model accuracy over time (with ground truth)
- Error rates and types
- Resource utilization (CPU, GPU, memory)
- User engagement metrics

This architecture provides a solid foundation for a production-ready AI content detection platform while maintaining honesty about limitations and uncertainties.
