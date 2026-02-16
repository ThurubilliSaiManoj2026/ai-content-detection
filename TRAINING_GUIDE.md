# Model Training Guide

## Overview

This guide explains how to collect datasets, train detection models, evaluate performance, and understand limitations. Training AI detection models requires careful attention to data quality, balanced sampling, and ethical considerations.

## Table of Contents

1. [Data Collection](#data-collection)
2. [Data Preprocessing](#data-preprocessing)
3. [Training Text Detection Models](#training-text-detection-models)
4. [Training Image Detection Models](#training-image-detection-models)
5. [Training Video Detection Models](#training-video-detection-models)
6. [Evaluation Metrics](#evaluation-metrics)
7. [Avoiding Overfitting](#avoiding-overfitting)
8. [Limitations and Ethical Considerations](#limitations-and-ethical-considerations)

---

## Data Collection

### Text Data

**Human-Created Text Sources:**
- **News articles**: Reuters, AP, BBC archives (with proper licensing)
- **Academic papers**: arXiv, PubMed, academic journals
- **Books**: Project Gutenberg, public domain literature
- **Social media**: Reddit posts, Twitter threads (anonymized, with permission)
- **Essays and blogs**: Personal writing samples (with consent)

**AI-Generated Text Sources:**
- Generate text using multiple AI models:
  - GPT-3.5, GPT-4
  - Claude (various versions)
  - Llama 2, Llama 3
  - Mistral, Mixtral
- Use diverse prompts:
  - News-style writing
  - Academic writing
  - Creative fiction
  - Technical documentation
  - Conversational text
- Vary generation parameters:
  - Temperature: 0.3 to 1.5
  - Top-p: 0.7 to 0.95
  - Different system prompts

**Required Dataset Size:**
- Minimum: 50,000 samples per class
- Recommended: 100,000+ samples per class
- Distribution: 50/50 human/AI split

**Data Collection Script Example:**

```python
import anthropic
import openai
import json
from tqdm import tqdm

class TextDataCollector:
    def __init__(self):
        self.anthropic_client = anthropic.Anthropic(api_key="...")
        self.openai_client = openai.OpenAI(api_key="...")
    
    def generate_ai_samples(self, prompts, num_samples=10000):
        """Generate AI text samples from multiple models"""
        samples = []
        
        for prompt in tqdm(prompts):
            # Claude
            claude_response = self.anthropic_client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}]
            )
            samples.append({
                "text": claude_response.content[0].text,
                "model": "claude-3-5-sonnet",
                "label": "ai",
                "prompt": prompt
            })
            
            # GPT-4
            gpt_response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000
            )
            samples.append({
                "text": gpt_response.choices[0].message.content,
                "model": "gpt-4",
                "label": "ai",
                "prompt": prompt
            })
        
        return samples
    
    def collect_human_samples(self, sources):
        """Collect human-written text from various sources"""
        # Implementation depends on data sources
        # Example: scraping news APIs, reading books, etc.
        pass
```

### Image Data

**Real Image Sources:**
- **Photography databases**: Flickr (with CC licenses), Unsplash, Pexels
- **Datasets**: COCO, ImageNet subsets, Open Images
- **User contributions**: Collect with explicit consent
- **Camera sources**: DSLR photos, smartphone photos (various brands)

**AI-Generated Image Sources:**
- Generate using multiple models:
  - Stable Diffusion (1.5, 2.1, XL)
  - DALL-E 2, DALL-E 3
  - Midjourney (with permission)
  - Adobe Firefly
- Vary generation parameters:
  - Different prompts (objects, scenes, styles)
  - Different seeds
  - Different guidance scales
  - Various resolutions

**Required Dataset Size:**
- Minimum: 100,000 images per class
- Recommended: 250,000+ images per class
- Diverse subjects: people, landscapes, objects, abstract

**Image Collection Script:**

```python
from diffusers import StableDiffusionPipeline
import torch
from PIL import Image
import os

class ImageDataCollector:
    def __init__(self):
        self.pipe = StableDiffusionPipeline.from_pretrained(
            "stabilityai/stable-diffusion-2-1",
            torch_dtype=torch.float16
        )
        self.pipe.to("cuda")
    
    def generate_ai_images(self, prompts, output_dir="data/ai_images"):
        """Generate AI images"""
        os.makedirs(output_dir, exist_ok=True)
        
        for idx, prompt in enumerate(prompts):
            # Generate with different seeds
            for seed in range(5):
                generator = torch.Generator("cuda").manual_seed(seed)
                image = self.pipe(
                    prompt,
                    generator=generator,
                    num_inference_steps=50
                ).images[0]
                
                image.save(f"{output_dir}/{idx}_{seed}.png")
                
                # Save metadata
                with open(f"{output_dir}/{idx}_{seed}.json", "w") as f:
                    json.dump({
                        "prompt": prompt,
                        "model": "stable-diffusion-2.1",
                        "seed": seed,
                        "label": "ai"
                    }, f)
```

### Video Data

**Real Video Sources:**
- YouTube (with permission/licensing)
- Public domain video archives
- User-submitted content (with consent)
- Professional footage databases

**AI-Generated Video Sources:**
- Generated using:
  - Runway Gen-2
  - Pika Labs
  - Stable Video Diffusion
- Deepfakes created with:
  - DeepFaceLab
  - FaceSwap
  - First Order Motion Model

**Required Dataset Size:**
- Minimum: 5,000 videos per class
- Recommended: 10,000+ videos per class
- Vary duration: 5-60 seconds
- Diverse content: faces, landscapes, actions

---

## Data Preprocessing

### Text Preprocessing

```python
import re
from typing import List

def preprocess_text_dataset(texts: List[str]) -> List[str]:
    """Clean and normalize text data"""
    processed = []
    
    for text in texts:
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that may bias model
        # (but keep punctuation for stylometric analysis)
        text = re.sub(r'[^\w\s.,!?;:\'\"-]', '', text)
        
        # Basic length filtering
        if len(text) < 100:  # Skip very short texts
            continue
        if len(text) > 10000:  # Truncate very long texts
            text = text[:10000]
        
        processed.append(text.strip())
    
    return processed

def create_balanced_dataset(human_texts, ai_texts):
    """Create balanced train/val/test splits"""
    from sklearn.model_selection import train_test_split
    
    # Ensure equal numbers
    min_size = min(len(human_texts), len(ai_texts))
    human_texts = human_texts[:min_size]
    ai_texts = ai_texts[:min_size]
    
    # Create labels
    labels = [0] * len(human_texts) + [1] * len(ai_texts)
    texts = human_texts + ai_texts
    
    # Split: 70% train, 15% val, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    return {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test)
    }
```

### Image Preprocessing

```python
import torch
from torchvision import transforms
from PIL import Image

def get_image_transforms(augment=False):
    """Get image preprocessing transforms"""
    if augment:
        # Training augmentation
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomRotation(5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        # Validation/test preprocessing
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

class ImageDataset(torch.utils.data.Dataset):
    """Custom dataset for image classification"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
```

---

## Training Text Detection Models

### Approach 1: Fine-tuning Transformer Model

```python
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AdamW, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

class TextClassifier(nn.Module):
    """BERT-based text classifier"""
    
    def __init__(self, model_name="distilbert-base-uncased"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768, 2)  # Binary classification
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]  # CLS token
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits

def train_text_model(train_loader, val_loader, num_epochs=5):
    """Train text detection model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = TextClassifier().to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    criterion = nn.CrossEntropyLoss()
    
    # Learning rate scheduler
    total_steps = len(train_loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps
    )
    
    best_val_acc = 0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == labels).sum().item()
        
        train_acc = train_correct / len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_correct = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                logits = model(input_ids, attention_mask)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == labels).sum().item()
        
        val_acc = val_correct / len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}: Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_text_model.pt")
    
    return model
```

### Approach 2: Ensemble with Perplexity

```python
class EnsembleTextDetector:
    """Combine transformer + perplexity + stylometry"""
    
    def __init__(self):
        self.classifier = TextClassifier()
        self.classifier.load_state_dict(torch.load("best_text_model.pt"))
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")
        
    def predict(self, text):
        # Get classifier prediction
        classifier_score = self.get_classifier_score(text)
        
        # Get perplexity score
        perplexity = self.calculate_perplexity(text)
        perplexity_score = 1.0 - min((perplexity - 10) / 190, 1.0)
        
        # Get stylometry score
        features = self.extract_features(text)
        stylometry_score = self.analyze_features(features)
        
        # Weighted ensemble
        final_score = (
            0.5 * classifier_score +
            0.3 * perplexity_score +
            0.2 * stylometry_score
        )
        
        return final_score
```

---

## Training Image Detection Models

### Transfer Learning Approach

```python
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader

class ImageClassifier(nn.Module):
    """ResNet50-based image classifier"""
    
    def __init__(self, pretrained=True):
        super().__init__()
        # Load pretrained ResNet50
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Replace final layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)  # Binary: real vs AI
        )
    
    def forward(self, x):
        return self.resnet(x)

def train_image_model(train_loader, val_loader, num_epochs=20):
    """Train image detection model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = ImageClassifier().to(device)
    
    # Use different learning rates for pretrained and new layers
    optimizer = torch.optim.Adam([
        {'params': model.resnet.fc.parameters(), 'lr': 1e-3},
        {'params': [p for n, p in model.named_parameters() 
                   if 'fc' not in n], 'lr': 1e-4}
    ])
    
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    
    best_val_acc = 0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_correct += (preds == labels).sum().item()
        
        train_acc = train_correct / len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_correct = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
        
        val_acc = val_correct / len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}: Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        scheduler.step(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc
            }, "best_image_model.pt")
    
    return model
```

---

## Training Video Detection Models

Video detection typically uses the trained image detector + temporal analysis:

```python
class VideoClassifier:
    """Video detection using frame analysis + temporal features"""
    
    def __init__(self, image_model):
        self.image_model = image_model
        self.temporal_model = nn.LSTM(
            input_size=512,  # Features from image model
            hidden_size=256,
            num_layers=2,
            batch_first=True
        )
        self.classifier = nn.Linear(256, 2)
    
    def train(self, video_dataset, num_epochs=10):
        """Train temporal model on video sequences"""
        # Extract features for all frames
        # Train LSTM to capture temporal patterns
        # This is more complex and requires specialized implementation
        pass
```

---

## Evaluation Metrics

### Comprehensive Evaluation

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(model, test_loader, device):
    """Comprehensive model evaluation"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs, labels = batch
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of AI class
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds),
        'auc_roc': roc_auc_score(all_labels, all_probs)
    }
    
    print("=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)
    for metric, value in metrics.items():
        print(f"{metric.upper()}: {value:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    
    # ROC Curve
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'AUC = {metrics["auc_roc"]:.4f}')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig('roc_curve.png')
    
    # Detailed classification report
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(all_labels, all_preds, 
                               target_names=['Human', 'AI']))
    
    return metrics

def analyze_errors(model, test_loader, device):
    """Analyze common error patterns"""
    model.eval()
    
    false_positives = []  # Human predicted as AI
    false_negatives = []  # AI predicted as Human
    
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(test_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            
            # Identify errors
            for i, (pred, label) in enumerate(zip(preds, labels)):
                if pred == 1 and label == 0:
                    false_positives.append(batch_idx * len(inputs) + i)
                elif pred == 0 and label == 1:
                    false_negatives.append(batch_idx * len(inputs) + i)
    
    print(f"\nFalse Positives (Human → AI): {len(false_positives)}")
    print(f"False Negatives (AI → Human): {len(false_negatives)}")
    
    # Analyze these samples to understand failure modes
    return false_positives, false_negatives
```

### Why 100% Accuracy is Impossible

**Fundamental Limitations:**

1. **Overlapping Distributions**: Human and AI-generated content exist on a continuum, not distinct categories
2. **Adversarial Generation**: AI models can be specifically trained to evade detection
3. **Quality Variation**: Some human content resembles AI patterns (formulaic writing), and some AI content appears very human-like
4. **Domain Shift**: Models trained on one AI system may not generalize to new, unseen AI systems
5. **Paraphrasing**: AI text can be rephrased by humans, making it hybrid
6. **Human Editing**: AI output can be edited by humans to appear more natural

**Expected Performance:**
- State-of-the-art models: 85-95% accuracy
- Real-world deployment: 80-90% accuracy (lower due to domain shift)
- Against adversarial content: 60-75% accuracy

---

## Avoiding Overfitting

### Techniques

```python
# 1. Data Augmentation (for images)
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Dropout
model = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.5),  # Drop 50% of neurons during training
    nn.Linear(256, 2)
)

# 3. Early Stopping
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
    
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

# 4. L2 Regularization
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# 5. Cross-Validation
from sklearn.model_selection import KFold

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
    # Train model on this fold
    pass

# 6. Diverse Training Data
# Ensure data comes from multiple AI models and domains
```

---

## Limitations and Ethical Considerations

### Technical Limitations

**Built into the System:**

```python
class DetectionResult:
    def __init__(self, score, confidence):
        self.score = score
        self.confidence = confidence
        self.disclaimer = self._generate_disclaimer()
    
    def _generate_disclaimer(self):
        return """
        IMPORTANT LIMITATIONS:
        
        1. This is a probabilistic estimate, not definitive proof
        2. Accuracy varies by content type and AI model
        3. New AI models may not be detected accurately
        4. Human-AI collaboration is difficult to detect
        5. False positives and false negatives will occur
        6. Not suitable as sole evidence in formal proceedings
        7. Requires human review and contextual judgment
        
        Use this tool as ONE input in your decision-making process.
        """
```

### Ethical Considerations

1. **Avoid Harm**: Don't use for unfair accusations or discrimination
2. **Transparency**: Always disclose when using AI detection
3. **Human Oversight**: Require human review of results
4. **Privacy**: Don't collect user data without consent
5. **Bias**: Monitor for demographic or topical biases
6. **Access**: Consider who has access to detection tools

### Continuous Improvement

```python
class ModelMonitoring:
    """Monitor model performance over time"""
    
    def log_prediction(self, prediction, ground_truth=None):
        """Log predictions for monitoring"""
        # Track metrics over time
        # Detect distribution shift
        # Alert if performance degrades
        pass
    
    def analyze_drift(self):
        """Detect if data distribution has changed"""
        # Compare recent predictions to training distribution
        # Flag if significant drift detected
        pass
    
    def retrain_schedule(self):
        """Schedule model retraining"""
        # Retrain quarterly or when drift detected
        # Incorporate new AI models and feedback
        pass
```

---

## Next Steps

1. Collect your initial dataset (50k+ samples per class)
2. Train baseline models using the scripts above
3. Evaluate on hold-out test set
4. Deploy with clear disclaimers
5. Monitor performance and collect feedback
6. Retrain regularly with new data

Remember: **AI detection is probabilistic, not deterministic. Build systems that acknowledge uncertainty and require human judgment.**
