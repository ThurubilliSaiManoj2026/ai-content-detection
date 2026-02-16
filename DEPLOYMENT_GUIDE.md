# Deployment Guide

## Overview

This guide covers deploying the AI Content Detection Platform for production use, including infrastructure setup, scaling strategies, and monitoring.

## Table of Contents

1. [Local Development](#local-development)
2. [Docker Deployment](#docker-deployment)
3. [Cloud Deployment](#cloud-deployment)
4. [Scaling for Production](#scaling-for-production)
5. [Monitoring and Logging](#monitoring-and-logging)
6. [Security Considerations](#security-considerations)

---

## Local Development

### Prerequisites

- Python 3.9+
- Node.js 16+
- CUDA-capable GPU (recommended for model inference)
- 16GB+ RAM

### Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download models (first time only)
python scripts/download_models.py

# Run development server
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Or with auto-reload
python main.py
```

### Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev

# Build for production
npm run build
```

### Environment Variables

Create `.env` file in backend directory:

```env
# API Settings
DEBUG=True
API_TITLE="AI Content Detection API"
API_VERSION="1.0.0"

# File Limits
MAX_FILE_SIZE_MB=100
MAX_VIDEO_DURATION=300

# Model Paths
TEXT_MODEL_PATH="models/text_classifier.pt"
IMAGE_MODEL_PATH="models/image_classifier.pt"

# CORS (for development)
CORS_ORIGINS=["http://localhost:3000","http://localhost:5173"]

# Rate Limiting
RATE_LIMIT_ENABLED=True
RATE_LIMIT_PER_MINUTE=10
```

---

## Docker Deployment

### Dockerfile for Backend

```dockerfile
# backend/Dockerfile
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download models
RUN python -c "from transformers import AutoTokenizer, AutoModel; \
    AutoTokenizer.from_pretrained('distilbert-base-uncased'); \
    AutoModel.from_pretrained('distilbert-base-uncased')"

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Dockerfile for Frontend

```dockerfile
# frontend/Dockerfile
FROM node:16-alpine AS builder

WORKDIR /app

# Copy package files
COPY package*.json ./

# Install dependencies
RUN npm ci

# Copy source code
COPY . .

# Build application
RUN npm run build

# Production stage
FROM nginx:alpine

# Copy built files
COPY --from=builder /app/dist /usr/share/nginx/html

# Copy nginx config
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
```

### Docker Compose

```yaml
# docker-compose.yml
version: '3.8'

services:
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    environment:
      - DEBUG=False
      - CORS_ORIGINS=["http://localhost:3000"]
    volumes:
      - ./models:/app/models
      - ./uploads:/app/uploads
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
  
  frontend:
    build: ./frontend
    ports:
      - "3000:80"
    depends_on:
      - backend
    environment:
      - REACT_APP_API_URL=http://localhost:8000

  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data

volumes:
  redis_data:
```

### Running with Docker

```bash
# Build and start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# Rebuild after changes
docker-compose up -d --build
```

---

## Cloud Deployment

### AWS Deployment

#### Architecture

```
┌─────────────────────────────────────────────────────────┐
│ CloudFront (CDN) → Frontend (S3 Static Hosting)        │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ Application Load Balancer                               │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ ECS/Fargate or EC2 Auto Scaling Group                  │
│ ├── Backend Container 1 (with GPU - g4dn instance)     │
│ ├── Backend Container 2 (with GPU)                     │
│ └── Backend Container 3 (with GPU)                     │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ ElastiCache (Redis) for caching/rate limiting          │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ S3 Bucket for model weights and temporary files        │
└─────────────────────────────────────────────────────────┘
```

#### Terraform Configuration

```hcl
# infrastructure/terraform/main.tf

provider "aws" {
  region = "us-east-1"
}

# S3 bucket for frontend
resource "aws_s3_bucket" "frontend" {
  bucket = "ai-detector-frontend"
  acl    = "public-read"

  website {
    index_document = "index.html"
    error_document = "index.html"
  }
}

# CloudFront distribution
resource "aws_cloudfront_distribution" "frontend" {
  origin {
    domain_name = aws_s3_bucket.frontend.bucket_regional_domain_name
    origin_id   = "S3-frontend"
  }

  enabled             = true
  default_root_object = "index.html"

  default_cache_behavior {
    allowed_methods  = ["GET", "HEAD"]
    cached_methods   = ["GET", "HEAD"]
    target_origin_id = "S3-frontend"

    forwarded_values {
      query_string = false
      cookies {
        forward = "none"
      }
    }

    viewer_protocol_policy = "redirect-to-https"
    min_ttl                = 0
    default_ttl            = 3600
    max_ttl                = 86400
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    cloudfront_default_certificate = true
  }
}

# ECS cluster for backend
resource "aws_ecs_cluster" "backend" {
  name = "ai-detector-backend"
}

# EC2 instance with GPU for model inference
resource "aws_instance" "gpu_server" {
  ami           = "ami-0c55b159cbfafe1f0"  # Deep Learning AMI
  instance_type = "g4dn.xlarge"  # T4 GPU

  tags = {
    Name = "ai-detector-gpu-server"
  }

  user_data = <<-EOF
    #!/bin/bash
    docker pull your-registry/ai-detector-backend:latest
    docker run -d -p 8000:8000 --gpus all your-registry/ai-detector-backend:latest
  EOF
}

# Application Load Balancer
resource "aws_lb" "backend" {
  name               = "ai-detector-alb"
  internal           = false
  load_balancer_type = "application"
  subnets            = var.subnet_ids
}

# ElastiCache Redis
resource "aws_elasticache_cluster" "redis" {
  cluster_id           = "ai-detector-cache"
  engine               = "redis"
  node_type            = "cache.t3.micro"
  num_cache_nodes      = 1
  parameter_group_name = "default.redis6.x"
}
```

### GCP Deployment

```bash
# Build and push to Google Container Registry
gcloud builds submit --tag gcr.io/PROJECT_ID/ai-detector-backend backend/
gcloud builds submit --tag gcr.io/PROJECT_ID/ai-detector-frontend frontend/

# Deploy to Cloud Run (backend)
gcloud run deploy ai-detector-backend \
  --image gcr.io/PROJECT_ID/ai-detector-backend \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 8Gi \
  --cpu 4

# Deploy to Cloud Storage (frontend)
gsutil -m cp -r frontend/dist/* gs://ai-detector-frontend/
```

### Azure Deployment

```bash
# Create container registry
az acr create --resource-group ai-detector --name aidetectoracr --sku Basic

# Build and push images
az acr build --registry aidetectoracr --image backend backend/
az acr build --registry aidetectoracr --image frontend frontend/

# Deploy to Azure Container Instances
az container create \
  --resource-group ai-detector \
  --name ai-detector-backend \
  --image aidetectoracr.azurecr.io/backend \
  --cpu 4 \
  --memory 16 \
  --gpu-count 1 \
  --gpu-sku V100
```

---

## Scaling for Production

### Horizontal Scaling

#### Load Balancer + Multiple Workers

```yaml
# kubernetes/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ai-detector-backend
spec:
  replicas: 3  # Scale to 3 instances
  selector:
    matchLabels:
      app: ai-detector-backend
  template:
    metadata:
      labels:
        app: ai-detector-backend
    spec:
      containers:
      - name: backend
        image: your-registry/ai-detector-backend:latest
        ports:
        - containerPort: 8000
        resources:
          limits:
            nvidia.com/gpu: 1  # Request GPU
            memory: "8Gi"
            cpu: "4"
        env:
        - name: DEBUG
          value: "False"

---
apiVersion: v1
kind: Service
metadata:
  name: ai-detector-backend-service
spec:
  type: LoadBalancer
  ports:
  - port: 80
    targetPort: 8000
  selector:
    app: ai-detector-backend

---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: ai-detector-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: ai-detector-backend
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

### Async Task Queue

For long-running video processing:

```python
# backend/celery_app.py
from celery import Celery

celery_app = Celery(
    'ai_detector',
    broker='redis://localhost:6379/0',
    backend='redis://localhost:6379/1'
)

@celery_app.task
def process_video_async(video_path, task_id):
    """Process video asynchronously"""
    from services.video_detector import VideoDetector
    from services.image_detector import ImageDetector
    
    image_detector = ImageDetector()
    video_detector = VideoDetector(image_detector)
    
    result = video_detector.detect(video_path)
    
    # Store result in Redis with task_id
    import redis
    r = redis.Redis()
    r.setex(f"result:{task_id}", 3600, json.dumps(result))
    
    return result

# Modified endpoint to return task_id immediately
@app.post("/api/v1/detect/video/async")
async def detect_video_async(file: UploadFile):
    import uuid
    task_id = str(uuid.uuid4())
    
    # Save file temporarily
    temp_path = f"/tmp/{task_id}.mp4"
    with open(temp_path, "wb") as f:
        f.write(await file.read())
    
    # Queue task
    process_video_async.delay(temp_path, task_id)
    
    return {"task_id": task_id, "status": "processing"}

@app.get("/api/v1/status/{task_id}")
async def check_status(task_id: str):
    import redis
    r = redis.Redis()
    
    result = r.get(f"result:{task_id}")
    if result:
        return {"status": "complete", "result": json.loads(result)}
    else:
        return {"status": "processing"}
```

### Caching Strategy

```python
# backend/utils/caching.py
import redis
import hashlib
import json

class ResultCache:
    def __init__(self):
        self.redis_client = redis.Redis(
            host='localhost',
            port=6379,
            decode_responses=True
        )
    
    def get_cache_key(self, file_content):
        """Generate cache key from file hash"""
        return hashlib.sha256(file_content).hexdigest()
    
    def get_cached_result(self, file_content):
        """Get cached result if exists"""
        key = self.get_cache_key(file_content)
        result = self.redis_client.get(f"cache:{key}")
        
        if result:
            return json.loads(result)
        return None
    
    def cache_result(self, file_content, result, ttl=3600):
        """Cache result for TTL seconds"""
        key = self.get_cache_key(file_content)
        self.redis_client.setex(
            f"cache:{key}",
            ttl,
            json.dumps(result)
        )
```

---

## Monitoring and Logging

### Prometheus Metrics

```python
# backend/monitoring.py
from prometheus_client import Counter, Histogram, Gauge
import time

# Metrics
request_count = Counter(
    'ai_detector_requests_total',
    'Total requests',
    ['endpoint', 'method']
)

request_duration = Histogram(
    'ai_detector_request_duration_seconds',
    'Request duration',
    ['endpoint']
)

active_requests = Gauge(
    'ai_detector_active_requests',
    'Active requests'
)

detection_score = Histogram(
    'ai_detector_score',
    'Detection scores',
    ['content_type']
)

# Middleware
@app.middleware("http")
async def monitor_requests(request, call_next):
    active_requests.inc()
    start_time = time.time()
    
    response = await call_next(request)
    
    duration = time.time() - start_time
    request_count.labels(
        endpoint=request.url.path,
        method=request.method
    ).inc()
    
    request_duration.labels(
        endpoint=request.url.path
    ).observe(duration)
    
    active_requests.dec()
    
    return response

# Expose metrics endpoint
from prometheus_client import make_asgi_app

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)
```

### Grafana Dashboard

```json
{
  "dashboard": {
    "title": "AI Detector Monitoring",
    "panels": [
      {
        "title": "Request Rate",
        "targets": [{
          "expr": "rate(ai_detector_requests_total[5m])"
        }]
      },
      {
        "title": "Average Detection Score",
        "targets": [{
          "expr": "avg(ai_detector_score)"
        }]
      },
      {
        "title": "P95 Latency",
        "targets": [{
          "expr": "histogram_quantile(0.95, ai_detector_request_duration_seconds)"
        }]
      },
      {
        "title": "Active Requests",
        "targets": [{
          "expr": "ai_detector_active_requests"
        }]
      }
    ]
  }
}
```

### Logging Configuration

```python
# backend/logging_config.py
import logging
import sys
from logging.handlers import RotatingFileHandler

def setup_logging():
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    
    # File handler (rotating)
    file_handler = RotatingFileHandler(
        'logs/app.log',
        maxBytes=10485760,  # 10MB
        backupCount=5
    )
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    file_handler.setFormatter(file_format)
    
    # Add handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger
```

---

## Security Considerations

### API Rate Limiting

```python
# backend/middleware/rate_limit.py
from fastapi import HTTPException, Request
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/api/v1/detect/text")
@limiter.limit("10/minute")
async def detect_text(request: Request, file: UploadFile):
    # Existing code
    pass
```

### Input Validation

```python
# backend/middleware/validation.py
from fastapi import HTTPException

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
ALLOWED_EXTENSIONS = {
    'text': ['.txt', '.docx'],
    'image': ['.jpg', '.jpeg', '.png', '.webp'],
    'video': ['.mp4', '.avi', '.mov']
}

async def validate_upload(file: UploadFile, content_type: str):
    # Check file extension
    extension = os.path.splitext(file.filename)[1].lower()
    if extension not in ALLOWED_EXTENSIONS.get(content_type, []):
        raise HTTPException(400, f"Invalid file type for {content_type}")
    
    # Check file size
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "File too large")
    
    await file.seek(0)  # Reset file pointer
    return True
```

### HTTPS Configuration

```nginx
# nginx.conf
server {
    listen 80;
    server_name api.aidetector.com;
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name api.aidetector.com;

    ssl_certificate /etc/letsencrypt/live/api.aidetector.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/api.aidetector.com/privkey.pem;
    
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;

    location / {
        proxy_pass http://backend:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

### Authentication (Optional)

```python
# backend/auth.py
from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt

security = HTTPBearer()

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=["HS256"]
        )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token")

# Protected endpoint
@app.post("/api/v1/detect/text")
async def detect_text(
    file: UploadFile,
    user = Depends(verify_token)
):
    # Only accessible with valid token
    pass
```

---

## Performance Optimization

### Model Optimization

```python
# Convert to ONNX for faster inference
import torch
import torch.onnx

model = YourModel()
model.load_state_dict(torch.load('model.pt'))
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    export_params=True,
    opset_version=11,
    input_names=['input'],
    output_names=['output']
)

# Use ONNX Runtime for inference
import onnxruntime as ort

session = ort.InferenceSession("model.onnx")
outputs = session.run(None, {"input": input_data.numpy()})
```

### Batch Processing

```python
@app.post("/api/v1/detect/batch")
async def detect_batch(files: List[UploadFile]):
    """Process multiple files in batch for efficiency"""
    
    # Collect all files
    images = []
    for file in files:
        content = await file.read()
        image = preprocess_image(content)
        images.append(image)
    
    # Batch process
    batch = torch.stack([transform(img) for img in images])
    
    with torch.no_grad():
        outputs = model(batch)
    
    # Return results
    results = [
        {"filename": file.filename, "score": score.item()}
        for file, score in zip(files, outputs)
    ]
    
    return results
```

---

## Health Checks and Graceful Shutdown

```python
import signal
import sys

@app.on_event("startup")
async def startup_event():
    logger.info("Application starting up")
    # Load models
    # Connect to Redis
    # Initialize monitoring

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Application shutting down")
    # Close connections
    # Save metrics
    # Cleanup temporary files

def signal_handler(sig, frame):
    logger.info('Graceful shutdown initiated')
    # Finish current requests
    # Close connections
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

@app.get("/api/v1/health/live")
async def liveness():
    """Kubernetes liveness probe"""
    return {"status": "alive"}

@app.get("/api/v1/health/ready")
async def readiness():
    """Kubernetes readiness probe"""
    # Check if models are loaded
    # Check if Redis is accessible
    # Check if system has resources
    
    if all_systems_ready:
        return {"status": "ready"}
    else:
        raise HTTPException(503, "Not ready")
```

---

## Checklist for Production Deployment

- [ ] Environment variables configured
- [ ] HTTPS enabled
- [ ] Rate limiting configured
- [ ] Logging and monitoring setup
- [ ] Error tracking (Sentry, etc.)
- [ ] Database backups (if applicable)
- [ ] Load testing completed
- [ ] Security audit completed
- [ ] Documentation updated
- [ ] Disaster recovery plan
- [ ] Scaling strategy defined
- [ ] Cost optimization reviewed
- [ ] Legal disclaimers in place
- [ ] Terms of service and privacy policy
- [ ] Incident response plan

The platform is now ready for production deployment!
