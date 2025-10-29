"""
DataForge Yelp Review Generation API
FastAPI backend for synthetic review generation with quality validation
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from pydantic_settings import BaseSettings
import uvicorn

from src.enhanced_batch_processor import EnhancedBatchProcessor
from src.batch_yelp_generator import BatchConfig
from src.review_quality_validator import ReviewQualityValidator
from src.enhanced_batch_processor import ScalingConfig


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Settings
class Settings(BaseSettings):
    """API settings loaded from environment variables"""

    app_name: str = "DataForge Yelp Review API"
    version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000

    # Generation settings
    default_batch_size: int = 10
    max_batch_size: int = 100
    max_concurrent_batches: int = 3
    memory_limit_gb: float = 6.0

    # Quality thresholds
    min_quality_score: float = 0.7
    quality_grade_filter: Optional[str] = "C"  # Allow up to grade C

    class Config:
        env_prefix = "DATAFORGE_"


settings = Settings()


# Pydantic Models
class ReviewRequest(BaseModel):
    """Request model for single review generation"""

    business_type: str = Field(
        ..., description="Type of business (restaurant, hotel, etc.)"
    )
    stars: int = Field(..., ge=1, le=5, description="Star rating (1-5)")
    count: int = Field(1, ge=1, le=50, description="Number of reviews to generate")
    quality_threshold: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Minimum quality score required"
    )

    @validator("business_type")
    def validate_business_type(cls, v):
        valid_types = ["restaurant", "hotel", "cafe", "bar", "store", "service"]
        if v.lower() not in valid_types:
            raise ValueError(f"business_type must be one of: {valid_types}")
        return v.lower()


class BatchRequest(BaseModel):
    """Request model for batch review generation"""

    business_type: str = Field(..., description="Type of business")
    star_distribution: Dict[str, int] = Field(
        ..., description="Distribution of star ratings"
    )
    total_reviews: int = Field(
        ..., ge=1, le=1000, description="Total number of reviews to generate"
    )
    batch_size: Optional[int] = Field(
        None, ge=1, le=100, description="Batch size for processing"
    )
    quality_threshold: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Minimum quality score"
    )
    enable_regeneration: bool = Field(
        True, description="Enable quality-based regeneration"
    )

    @validator("star_distribution")
    def validate_star_distribution(cls, v):
        valid_stars = ["1", "2", "3", "4", "5"]
        for star in v.keys():
            if star not in valid_stars:
                raise ValueError(f"Invalid star rating: {star}. Must be 1-5")
        return v


class QualityValidationRequest(BaseModel):
    """Request model for quality validation"""

    reviews: List[Dict[str, Any]] = Field(
        ..., description="List of reviews to validate"
    )
    business_type: str = Field(..., description="Type of business for context")

    @validator("reviews")
    def validate_reviews(cls, v):
        if not v:
            raise ValueError("reviews list cannot be empty")
        for review in v:
            if "text" not in review or "stars" not in review:
                raise ValueError('Each review must have "text" and "stars" fields')
        return v


class ReviewResponse(BaseModel):
    """Response model for generated reviews"""

    id: str
    text: str
    stars: int
    business_type: str
    quality_score: float
    quality_grade: str
    generated_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BatchResponse(BaseModel):
    """Response model for batch operations"""

    batch_id: str
    status: str
    total_reviews: int
    generated_reviews: int
    quality_stats: Dict[str, Any]
    created_at: datetime
    estimated_completion: Optional[datetime]


class QualityValidationResponse(BaseModel):
    """Response model for quality validation"""

    total_reviews: int
    average_quality: float
    grade_distribution: Dict[str, int]
    quality_distribution: Dict[str, int]
    detailed_results: List[Dict[str, Any]]
    validated_at: datetime


class APIStats(BaseModel):
    """API statistics response"""

    total_requests: int
    active_batches: int
    completed_batches: int
    failed_batches: int
    average_generation_time: float
    memory_usage_mb: float
    uptime_seconds: float


# Global state management
class APIState:
    """Global API state management"""

    def __init__(self):
        self.batch_processor: Optional[EnhancedBatchProcessor] = None
        self.quality_validator: Optional[ReviewQualityValidator] = None
        self.active_batches: Dict[str, Dict[str, Any]] = {}
        self.completed_batches: Dict[str, Dict[str, Any]] = {}
        self.request_count: int = 0
        self.start_time: float = time.time()

    async def initialize(self):
        """Initialize the API components"""
        logger.info("Initializing DataForge API components...")

        # Initialize quality validator
        self.quality_validator = ReviewQualityValidator()

        # Initialize batch processor with default config
        config = BatchConfig(
            generator_type="llm",
            model_name="phi-2",
            batch_size=settings.default_batch_size,
            max_concurrent=settings.max_concurrent_batches,
            memory_limit_gb=settings.memory_limit_gb,
        )

        scaling_config = ScalingConfig(
            max_workers=2,
            gpu_batch_size=8,
            memory_threshold_gb=settings.memory_limit_gb,
            checkpoint_interval=50,
            enable_gpu_acceleration=True,
            dynamic_batching=True,
            memory_preallocation=True,
            max_retries=2,
            recovery_enabled=True,
            enable_monitoring=True,
            metrics_interval=10,
        )

        self.batch_processor = EnhancedBatchProcessor(config, scaling_config)

        # Pre-load model to avoid delays on first request
        logger.info("Pre-loading LLM model for faster response times...")
        try:
            from src.yelp_local_llm_generator import LocalYelpLLMGenerator

            # Create a temporary generator instance to pre-load the model
            warmup_generator = LocalYelpLLMGenerator(model_name="phi-2")
            warmup_generator.load_model()  # Cache model in memory

            # Clean up the temporary instance (model stays loaded in memory)
            del warmup_generator
            import gc

            gc.collect()

            logger.info("✅ Model pre-loaded successfully")
        except Exception as e:
            logger.warning(f"⚠️ Model pre-loading failed: {e}")
            logger.info("Model will be loaded on first request instead")

        logger.info("API components initialized successfully")

    def get_stats(self) -> APIStats:
        """Get current API statistics"""
        import psutil
        import os

        process = psutil.Process(os.getpid())
        memory_usage_mb = process.memory_info().rss / 1024 / 1024

        return APIStats(
            total_requests=self.request_count,
            active_batches=len(self.active_batches),
            completed_batches=len(self.completed_batches),
            failed_batches=sum(
                1
                for batch in self.completed_batches.values()
                if batch.get("status") == "failed"
            ),
            average_generation_time=0.0,  # TODO: Calculate from batch data
            memory_usage_mb=memory_usage_mb,
            uptime_seconds=time.time() - self.start_time,
        )


api_state = APIState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    await api_state.initialize()
    yield
    # Shutdown
    logger.info("Shutting down DataForge API...")


# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="RESTful API for generating high-quality synthetic Yelp reviews with advanced quality validation",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "DataForge Yelp Review Generation API",
        "version": settings.version,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    stats = api_state.get_stats()
    return {"status": "healthy", "timestamp": datetime.now(), "stats": stats.dict()}


@app.post("/generate/reviews", response_model=List[ReviewResponse])
async def generate_reviews(request: ReviewRequest, background_tasks: BackgroundTasks):
    """Generate synthetic reviews with quality validation"""
    api_state.request_count += 1

    try:
        logger.info(
            f"Generating {request.count} {request.business_type} "
            f"reviews with {request.stars} stars"
        )

        # Set a timeout for generation (30 seconds max)
        try:
            reviews_data = await asyncio.wait_for(
                api_state.batch_processor.generate_batch(
                    business_type=request.business_type,
                    star_distribution={str(request.stars): request.count},
                    total_reviews=request.count,
                    quality_threshold=(
                        request.quality_threshold or settings.min_quality_score
                    ),
                ),
                timeout=30.0,  # 30 second timeout
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail="Review generation timed out. Try fewer reviews.",
            )

        # Validate quality
        quality_results = api_state.quality_validator.validate_reviews(
            reviews_data, request.business_type
        )

        # Format response
        responses = []
        for i, (review_data, quality) in enumerate(zip(reviews_data, quality_results)):
            response = ReviewResponse(
                id=f"review_{int(time.time())}_{i}",
                text=review_data["text"],
                stars=review_data["stars"],
                business_type=request.business_type,
                quality_score=quality.overall_quality_score,
                quality_grade=quality.quality_grade,
                generated_at=datetime.now(),
                metadata={
                    "sentiment_alignment": quality.sentiment_alignment,
                    "business_context_score": quality.business_context_score,
                    "vocabulary_richness_score": quality.vocabulary_richness_score,
                    "contextual_relevance_score": quality.contextual_relevance_score,
                    "issues": quality.issues,
                },
            )
            responses.append(response)

        logger.info(f"Generated {len(responses)} reviews successfully")
        return responses

    except Exception as e:
        logger.error(f"Error generating reviews: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/validate/quality", response_model=QualityValidationResponse)
async def validate_quality(request: QualityValidationRequest):
    """Validate quality of existing reviews"""
    api_state.request_count += 1

    try:
        logger.info(f"Validating quality of {len(request.reviews)} reviews")

        # Convert to expected format
        reviews_data = []
        for review in request.reviews:
            reviews_data.append(
                {
                    "id": review.get("id", f"review_{len(reviews_data)}"),
                    "text": review["text"],
                    "stars": review["stars"],
                }
            )

        # Validate quality
        quality_results = api_state.quality_validator.validate_reviews(
            reviews_data, request.business_type
        )

        # Calculate statistics
        total_reviews = len(quality_results)
        avg_quality = (
            sum(q.overall_quality_score for q in quality_results) / total_reviews
        )
        grade_distribution = {}
        quality_distribution = {"excellent": 0, "good": 0, "needs_improvement": 0}

        for quality in quality_results:
            grade = quality.quality_grade
            grade_distribution[grade] = grade_distribution.get(grade, 0) + 1

            if quality.overall_quality_score >= 0.9:
                quality_distribution["excellent"] += 1
            elif quality.overall_quality_score >= 0.7:
                quality_distribution["good"] += 1
            else:
                quality_distribution["needs_improvement"] += 1

        # Detailed results
        detailed_results = []
        for review_data, quality in zip(reviews_data, quality_results):
            detailed_results.append(
                {
                    "id": review_data["id"],
                    "quality_score": quality.overall_quality_score,
                    "quality_grade": quality.quality_grade,
                    "issues": quality.issues,
                    "metrics": {
                        "sentiment_alignment": quality.sentiment_alignment,
                        "business_context_score": quality.business_context_score,
                        "vocabulary_richness_score": quality.vocabulary_richness_score,
                        "contextual_relevance_score": quality.contextual_relevance_score,
                    },
                }
            )

        response = QualityValidationResponse(
            total_reviews=total_reviews,
            average_quality=round(avg_quality, 3),
            grade_distribution=grade_distribution,
            quality_distribution=quality_distribution,
            detailed_results=detailed_results,
            validated_at=datetime.now(),
        )

        logger.info(f"Quality validation completed for {total_reviews} reviews")
        return response

    except Exception as e:
        logger.error(f"Error validating quality: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Validation failed: {str(e)}")


@app.post("/batch/process", response_model=BatchResponse)
async def process_batch(request: BatchRequest, background_tasks: BackgroundTasks):
    """Process large batch of reviews asynchronously"""
    api_state.request_count += 1

    try:
        batch_id = f"batch_{int(time.time())}_{api_state.request_count}"

        logger.info(
            f"Starting batch {batch_id} for {request.total_reviews} {request.business_type} reviews"
        )

        # Initialize batch tracking
        api_state.active_batches[batch_id] = {
            "batch_id": batch_id,
            "status": "processing",
            "business_type": request.business_type,
            "total_reviews": request.total_reviews,
            "star_distribution": request.star_distribution,
            "quality_threshold": request.quality_threshold
            or settings.min_quality_score,
            "enable_regeneration": request.enable_regeneration,
            "created_at": datetime.now(),
            "progress": 0.0,
        }

        # Start background processing
        background_tasks.add_task(
            process_batch_background,
            batch_id,
            request.business_type,
            request.star_distribution,
            request.total_reviews,
            request.batch_size or settings.default_batch_size,
            request.quality_threshold or settings.min_quality_score,
            request.enable_regeneration,
        )

        # Estimate completion time (rough estimate: 2 seconds per review)
        estimated_completion = datetime.now() + timedelta(
            seconds=request.total_reviews * 2
        )

        response = BatchResponse(
            batch_id=batch_id,
            status="processing",
            total_reviews=request.total_reviews,
            generated_reviews=0,
            quality_stats={},
            created_at=datetime.now(),
            estimated_completion=estimated_completion,
        )

        return response

    except Exception as e:
        logger.error(f"Error starting batch processing: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Batch processing failed: {str(e)}"
        )


async def process_batch_background(
    batch_id: str,
    business_type: str,
    star_distribution: Dict[str, int],
    total_reviews: int,
    batch_size: int,
    quality_threshold: float,
    enable_regeneration: bool,
):
    """Background task for batch processing"""
    try:
        logger.info(f"Processing batch {batch_id} in background")

        # Process the batch
        results = await api_state.batch_processor.generate_batch(
            business_type=business_type,
            star_distribution=star_distribution,
            total_reviews=total_reviews,
            quality_threshold=quality_threshold,
            enable_regeneration=enable_regeneration,
        )

        # Validate final quality
        quality_results = api_state.quality_validator.validate_reviews(
            results, business_type
        )

        # Calculate quality statistics
        avg_quality = sum(q.overall_quality_score for q in quality_results) / len(
            quality_results
        )
        grade_distribution = {}
        for q in quality_results:
            grade_distribution[q.quality_grade] = (
                grade_distribution.get(q.quality_grade, 0) + 1
            )

        # Move to completed
        api_state.completed_batches[batch_id] = {
            "batch_id": batch_id,
            "status": "completed",
            "business_type": business_type,
            "total_reviews": len(results),
            "results": results,
            "quality_results": [q.__dict__ for q in quality_results],
            "quality_stats": {
                "average_quality": avg_quality,
                "grade_distribution": grade_distribution,
                "total_generated": len(results),
            },
            "completed_at": datetime.now(),
        }

        # Remove from active
        api_state.active_batches.pop(batch_id, None)

        logger.info(
            f"Batch {batch_id} completed successfully " f"with {len(results)} reviews"
        )

    except Exception as e:
        logger.error(f"Batch {batch_id} failed: {str(e)}")

        # Mark as failed
        api_state.active_batches[batch_id] = {
            "batch_id": batch_id,
            "status": "failed",
            "error": str(e),
            "failed_at": datetime.now(),
        }


@app.get("/batch/{batch_id}", response_model=BatchResponse)
async def get_batch_status(batch_id: str):
    """Get status of a batch processing job"""
    # Check active batches
    if batch_id in api_state.active_batches:
        batch = api_state.active_batches[batch_id]
        return BatchResponse(
            batch_id=batch_id,
            status=batch.get("status", "processing"),
            total_reviews=batch.get("total_reviews", 0),
            generated_reviews=batch.get("generated_reviews", 0),
            quality_stats=batch.get("quality_stats", {}),
            created_at=batch.get("created_at", datetime.now()),
            estimated_completion=batch.get("estimated_completion"),
        )

    # Check completed batches
    if batch_id in api_state.completed_batches:
        batch = api_state.completed_batches[batch_id]
        return BatchResponse(
            batch_id=batch_id,
            status=batch.get("status", "unknown"),
            total_reviews=batch.get("total_reviews", 0),
            generated_reviews=batch.get("quality_stats", {}).get("total_generated", 0),
            quality_stats=batch.get("quality_stats", {}),
            created_at=batch.get("completed_at", datetime.now()),
            estimated_completion=None,
        )

    # Batch not found
    raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")


@app.get("/stats", response_model=APIStats)
async def get_api_stats():
    """Get API statistics"""
    return api_state.get_stats()


@app.delete("/batch/{batch_id}")
async def cancel_batch(batch_id: str):
    """Cancel a running batch (if supported)"""
    if batch_id in api_state.active_batches:
        # In a real implementation, you'd signal the background task to stop
        api_state.active_batches[batch_id]["status"] = "cancelled"
        return {"message": f"Batch {batch_id} cancelled"}

    raise HTTPException(status_code=404, detail=f"Active batch {batch_id} not found")


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info",
    )
