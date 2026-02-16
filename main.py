"""
AI Content Detection Platform - FastAPI Backend
Main application entry point with API routes
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import logging
import time
from datetime import datetime

from services.text_detector import TextDetector
from services.image_detector import ImageDetector
from services.video_detector import VideoDetector
from utils.preprocessing import validate_file_type, preprocess_text, preprocess_image
from config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Content Detection API",
    description="Probabilistic detection of AI-generated content",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize detectors (loaded once at startup)
text_detector = None
image_detector = None
video_detector = None


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global text_detector, image_detector, video_detector
    
    logger.info("Loading detection models...")
    try:
        text_detector = TextDetector()
        image_detector = ImageDetector()
        video_detector = VideoDetector(image_detector)
        logger.info("All models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down AI Content Detection API")


# Response models
class SegmentResult(BaseModel):
    id: int
    text: Optional[str] = None
    score: float
    start_idx: Optional[int] = None
    end_idx: Optional[int] = None


class FrameResult(BaseModel):
    frame_number: int
    timestamp: float
    score: float


class DetectionResult(BaseModel):
    overall_score: float
    confidence: str
    segments: Optional[List[SegmentResult]] = None
    frames: Optional[List[FrameResult]] = None
    metadata: dict


# API Routes
@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "AI Content Detection API",
        "version": "1.0.0",
        "endpoints": {
            "text": "/api/v1/detect/text",
            "image": "/api/v1/detect/image",
            "video": "/api/v1/detect/video",
            "health": "/api/v1/health"
        }
    }


@app.get("/api/v1/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": {
            "text": text_detector is not None,
            "image": image_detector is not None,
            "video": video_detector is not None
        }
    }


@app.post("/api/v1/detect/text", response_model=DetectionResult)
async def detect_text(file: UploadFile = File(...)):
    """
    Detect AI-generated text content
    
    Args:
        file: Text file (.txt, .docx) to analyze
        
    Returns:
        DetectionResult with overall score and paragraph-level analysis
    """
    start_time = time.time()
    
    try:
        # Validate file type
        if not validate_file_type(file.filename, ["txt", "docx"]):
            raise HTTPException(400, "Invalid file type. Expected .txt or .docx")
        
        # Read file content
        content = await file.read()
        
        # Preprocess text
        text = preprocess_text(content, file.filename)
        
        if not text.strip():
            raise HTTPException(400, "File appears to be empty or unreadable")
        
        # Run detection
        logger.info(f"Analyzing text document: {file.filename}")
        result = text_detector.detect(text)
        
        processing_time = time.time() - start_time
        
        # Format response
        return DetectionResult(
            overall_score=result["overall_score"],
            confidence=result["confidence"],
            segments=[
                SegmentResult(
                    id=seg["id"],
                    text=seg["text"][:200] if len(seg["text"]) > 200 else seg["text"],  # Truncate long paragraphs
                    score=seg["score"],
                    start_idx=seg.get("start_idx"),
                    end_idx=seg.get("end_idx")
                )
                for seg in result.get("segments", [])
            ],
            metadata={
                "processing_time": processing_time,
                "model_version": "text-v1.0",
                "document_length": len(text),
                "num_paragraphs": len(result.get("segments", []))
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Text detection error: {e}")
        raise HTTPException(500, f"Text detection failed: {str(e)}")


@app.post("/api/v1/detect/image", response_model=DetectionResult)
async def detect_image(file: UploadFile = File(...)):
    """
    Detect AI-generated image content
    
    Args:
        file: Image file (jpg, png, webp) to analyze
        
    Returns:
        DetectionResult with confidence score and analysis
    """
    start_time = time.time()
    
    try:
        # Validate file type
        if not validate_file_type(file.filename, ["jpg", "jpeg", "png", "webp"]):
            raise HTTPException(400, "Invalid file type. Expected jpg, png, or webp")
        
        # Read file content
        content = await file.read()
        
        # Preprocess image
        image_array = preprocess_image(content)
        
        # Run detection
        logger.info(f"Analyzing image: {file.filename}")
        result = image_detector.detect(image_array, content)
        
        processing_time = time.time() - start_time
        
        # Format response
        return DetectionResult(
            overall_score=result["overall_score"],
            confidence=result["confidence"],
            metadata={
                "processing_time": processing_time,
                "model_version": "image-v1.0",
                "image_size": f"{result.get('width', 'unknown')}x{result.get('height', 'unknown')}",
                "has_metadata": result.get("has_metadata", False),
                "detected_artifacts": result.get("artifacts", [])
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Image detection error: {e}")
        raise HTTPException(500, f"Image detection failed: {str(e)}")


@app.post("/api/v1/detect/video", response_model=DetectionResult)
async def detect_video(file: UploadFile = File(...)):
    """
    Detect AI-generated video content
    
    Args:
        file: Video file (mp4, avi, mov) to analyze
        
    Returns:
        DetectionResult with overall score and frame-level analysis
    """
    start_time = time.time()
    
    try:
        # Validate file type
        if not validate_file_type(file.filename, ["mp4", "avi", "mov"]):
            raise HTTPException(400, "Invalid file type. Expected mp4, avi, or mov")
        
        # Save temporary file (videos are too large to process in memory)
        import tempfile
        import os
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        try:
            # Run detection
            logger.info(f"Analyzing video: {file.filename}")
            result = video_detector.detect(temp_path)
            
            processing_time = time.time() - start_time
            
            # Format response
            return DetectionResult(
                overall_score=result["overall_score"],
                confidence=result["confidence"],
                frames=[
                    FrameResult(
                        frame_number=frame["frame_number"],
                        timestamp=frame["timestamp"],
                        score=frame["score"]
                    )
                    for frame in result.get("frames", [])
                ],
                metadata={
                    "processing_time": processing_time,
                    "model_version": "video-v1.0",
                    "total_frames": result.get("total_frames", 0),
                    "fps": result.get("fps", 0),
                    "duration": result.get("duration", 0),
                    "temporal_consistency": result.get("temporal_consistency", 0)
                }
            )
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Video detection error: {e}")
        raise HTTPException(500, f"Video detection failed: {str(e)}")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.DEBUG else "An error occurred"
        }
    )


if __name__ == "__main__":
    import uvicorn
import utils.transport
import utils.session
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
