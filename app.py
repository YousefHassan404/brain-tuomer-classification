# from fastapi import FastAPI, HTTPException, Request, File, UploadFile
# from fastapi.responses import HTMLResponse, JSONResponse
# from fastapi.staticfiles import StaticFiles
# from fastapi.templating import Jinja2Templates
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from typing import List, Optional
# import numpy as np
# import joblib
# import os
# import uvicorn
# import torch
# import torch.nn as nn
# import timm
# from torchvision import transforms
# from PIL import Image
# import io
# import cv2
# import logging

# # Configure logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# # Environment configuration
# class Config:
#     DEBUG = os.getenv("DEBUG", "false").lower() == "true"
#     HOST = os.getenv("HOST", "0.0.0.0")
#     PORT = int(os.getenv("PORT", 5000))
#     WORKERS = int(os.getenv("WORKERS", 1))
#     ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
#     ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:8080,http://localhost:3000").split(",")
#     MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 10 * 1024 * 1024))  # 10MB

# config = Config()

# app = FastAPI(
#     title="Brain Tumor Classification API",
#     description="API for brain tumor classification using Xception-CBAM model",
#     version="1.0.0",
#     docs_url="/docs" if config.DEBUG else None,
#     redoc_url="/redoc" if config.DEBUG else None
# )

# # إعدادات CODRS المنقحة
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=config.ALLOWED_ORIGINS,
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Setup templates
# templates = Jinja2Templates(directory="templates")

# # Pydantic models for request/response
# class PredictionResponse(BaseModel):
#     prediction: str
#     confidence: float
#     probabilities: dict
#     class_name: str

# class HealthResponse(BaseModel):
#     status: str
#     model: str
#     device: str
#     classes: List[str]
#     environment: str

# # --------- Model Classes ---------

# class CBAMBlock(nn.Module):
#     def __init__(self, channels, reduction=16, kernel_size=7):
#         super(CBAMBlock, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)

#         self.fc = nn.Sequential(
#             nn.Conv2d(channels, channels // reduction, 1, bias=False),
#             nn.ReLU(),
#             nn.Conv2d(channels // reduction, channels, 1, bias=False)
#         )

#         self.sigmoid_channel = nn.Sigmoid()
#         self.conv_spatial = nn.Conv2d(2, 1, kernel_size=kernel_size,
#                                       padding=kernel_size // 2, bias=False)
#         self.sigmoid_spatial = nn.Sigmoid()

#     def forward(self, x):
#         avg_out = self.fc(self.avg_pool(x))
#         max_out = self.fc(self.max_pool(x))
#         x = x * self.sigmoid_channel(avg_out + max_out)

#         avg_out = torch.mean(x, dim=1, keepdim=True)
#         max_out, _ = torch.max(x, dim=1, keepdim=True)

#         spatial_out = self.sigmoid_spatial(self.conv_spatial(torch.cat([avg_out, max_out], dim=1)))
#         x = x * spatial_out

#         return x


# class Xception_CBAM(nn.Module):
#     def __init__(self, num_classes=4):
#         super(Xception_CBAM, self).__init__()
#         self.base_model = timm.create_model("xception", pretrained=False, num_classes=0)
#         self.cbam = CBAMBlock(2048)

#         self.classifier = nn.Sequential(
#             nn.Linear(2048, 512),
#             nn.ReLU(),
#             nn.Dropout(0.5),
#             nn.Linear(512, num_classes)
#         )

#     def forward(self, x):
#         x = self.base_model.forward_features(x)
#         x = self.cbam(x)
#         x = torch.mean(x, dim=[2, 3]) 
#         x = self.classifier(x)
#         return x

# # --------- Brain Tumor Classifier ---------

# class BrainTumorClassifier:
#     def __init__(self):
#         self.device = "cuda" if torch.cuda.is_available() else "cpu"
#         self.classes = ["glioma", "meningioma", "notumor", "pituitary"]
#         self.model = None
#         self.transform = transforms.Compose([
#             transforms.Resize((224, 224)),
#             transforms.ToTensor(),
#             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
#         ])
#         self.load_model()
    
#     def load_model(self):
#         try:
#             # Add safe globals for PyTorch loading (if available)
#             if hasattr(torch.serialization, 'add_safe_globals'):
#                 torch.serialization.add_safe_globals([Xception_CBAM, CBAMBlock])
            
#             # Path to the model file (now in the same directory)
#             model_path = os.path.join(os.path.dirname(__file__), "model", "best_model_full.pth")
            
#             if os.path.exists(model_path):
#                 self.model = torch.load(model_path, map_location=self.device, weights_only=False)
#                 self.model.eval()
#                 logger.info(f"Model loaded successfully from {model_path}")
#             else:
#                 logger.error(f"Model file not found at {model_path}")
#                 logger.error("Please ensure best_model_full.pth is in the classification_api folder")
#                 # Create a dummy model for fallback
#                 self.model = Xception_CBAM(num_classes=4)
#                 self.model.eval()
                
#         except Exception as e:
#             logger.error(f"Error loading model: {e}")
#             logger.error("Please ensure best_model_full.pth is in the classification_api folder")
#             # Create a dummy model as fallback
#             self.model = Xception_CBAM(num_classes=4)
#             self.model.eval()
        
#         self.model = self.model.to(self.device)
    
#     def preprocess_image(self, image):
#         """Preprocess image for model prediction"""
#         if isinstance(image, np.ndarray):
#             # Convert numpy array to PIL Image
#             image = Image.fromarray(image)
        
#         # Convert to RGB to avoid mode issues
#         if image.mode != 'RGB':
#             image = image.convert('RGB')
        
#         image_tensor = self.transform(image).unsqueeze(0)
#         return image_tensor.to(self.device)
    
#     def predict(self, image):
#         """Make prediction on image"""
#         try:
#             if self.model is None:
#                 raise Exception("Model not loaded")
            
#             # Preprocess image
#             image_tensor = self.preprocess_image(image)
            
#             # Make prediction
#             with torch.no_grad():
#                 output = self.model(image_tensor)
#                 probabilities = torch.softmax(output, dim=1)
#                 confidence, predicted_class = torch.max(probabilities, 1)
                
#                 predicted_class = predicted_class.item()
#                 confidence = confidence.item()
                
#                 # Convert to percentages
#                 probs_dict = {
#                     self.classes[i]: probabilities[0][i].item() * 100 
#                     for i in range(len(self.classes))
#                 }
                
#                 return {
#                     'prediction': self.classes[predicted_class],
#                     'confidence': confidence,
#                     'probabilities': probs_dict,
#                     'class_name': self.classes[predicted_class]
#                 }
                
#         except Exception as e:
#             raise Exception(f"Prediction failed: {str(e)}")

# # Initialize the classifier
# classifier = BrainTumorClassifier()

# @app.get("/", response_class=HTMLResponse)
# async def home(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

# @app.get("/api/health")
# async def health_check():
#     return {
#         "status": "healthy", 
#         "model": "Xception-CBAM Brain Tumor Classifier",
#         "device": classifier.device,
#         "classes": classifier.classes,
#         "environment": config.ENVIRONMENT
#     }

# @app.post("/api/predict", response_model=PredictionResponse)
# async def predict_image(file: UploadFile = File(...)):
#     try:
#         # Validate file size
#         if file.size and file.size > config.MAX_FILE_SIZE:
#             raise HTTPException(
#                 status_code=413, 
#                 detail=f"File too large. Maximum size is {config.MAX_FILE_SIZE // (1024*1024)}MB"
#             )
        
#         # Validate file type
#         if not file.content_type or not file.content_type.startswith('image/'):
#             raise HTTPException(
#                 status_code=400,
#                 detail="Invalid file type. Please upload an image file."
#             )
        
#         # Read uploaded image
#         contents = await file.read()
#         image = Image.open(io.BytesIO(contents))
        
#         # Make prediction
#         result = classifier.predict(image)
        
#         logger.info(f"Prediction made for file: {file.filename}")
#         return PredictionResponse(**result)
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"Prediction failed: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# @app.post("/api/predict_url", response_model=PredictionResponse)
# async def predict_from_url(url: str):
#     try:
#         # For now, this is a placeholder - in production you'd download from URL
#         raise HTTPException(
#             status_code=501, 
#             detail="URL prediction not implemented yet. Use file upload instead."
#         )
        
#     except Exception as e:
#         logger.error(f"URL prediction failed: {str(e)}")
#         raise HTTPException(status_code=500, detail=str(e))

# # Production-ready startup and shutdown events
# @app.on_event("startup")
# async def startup_event():
#     logger.info(f"Starting Brain Tumor Classification API in {config.ENVIRONMENT} mode")
#     logger.info(f"Model loaded on device: {classifier.device}")
#     logger.info(f"Server will run on {config.HOST}:{config.PORT}")
#     logger.info(f"CORS allowed origins: {config.ALLOWED_ORIGINS}")

# @app.on_event("shutdown")
# async def shutdown_event():
#     logger.info("Shutting down Brain Tumor Classification API")

# # Global exception handler
# @app.exception_handler(Exception)
# async def global_exception_handler(request: Request, exc: Exception):
#     logger.error(f"Global exception: {str(exc)}")
#     return JSONResponse(
#         status_code=500,
#         content={"detail": "Internal server error"}
#     )

# if __name__ == "__main__":
#     if config.DEBUG:
#         # Development mode with reload
#         uvicorn.run(
#             "app:app", 
#             host=config.HOST, 
#             port=config.PORT, 
#             reload=True,
#             log_level="info"
#         )
#     else:
#         # Production mode
#         uvicorn.run(
#             "app:app",
#             host=config.HOST,
#             port=config.PORT,
#             workers=config.WORKERS,
#             log_level="warning",
#             access_log=False
#         )


from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import numpy as np
import os
import uvicorn
import torch
import torch.nn as nn
import timm
from torchvision import transforms
from PIL import Image
import io
import logging
from huggingface_hub import hf_hub_download
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment configuration
class Config:
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 7860))
    ENVIRONMENT = os.getenv("ENVIRONMENT", "production")
    ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
    MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 10 * 1024 * 1024))  # 10MB
    MODEL_REPO_ID = os.getenv("MODEL_REPO_ID", "Yousef-404/best_model_full")
    MODEL_FILENAME = os.getenv("MODEL_FILENAME", "best_model_full.pth")
    CACHE_DIR = os.getenv("CACHE_DIR", "model_cache")

config = Config()

# Initialize FastAPI app
app = FastAPI(
    title="Brain Tumor Classification API",
    description="REST API for brain tumor classification using Xception-CBAM model",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class PredictionResponse(BaseModel):
    success: bool
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    class_name: str
    message: str = "Success"
    model_info: Dict[str, Any] = {}

class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    classes: List[str]
    environment: str
    model_source: str
    api_version: str

class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    message: str

# --------- Model Architecture ---------

class CBAMBlock(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAMBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )

        self.sigmoid_channel = nn.Sigmoid()
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=kernel_size,
                                      padding=kernel_size // 2, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        x = x * self.sigmoid_channel(avg_out + max_out)

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        spatial_out = self.sigmoid_spatial(self.conv_spatial(torch.cat([avg_out, max_out], dim=1)))
        x = x * spatial_out
        return x


class Xception_CBAM(nn.Module):
    def __init__(self, num_classes=4):
        super(Xception_CBAM, self).__init__()
        self.base_model = timm.create_model("xception", pretrained=False, num_classes=0)
        self.cbam = CBAMBlock(2048)

        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.base_model.forward_features(x)
        x = self.cbam(x)
        x = torch.mean(x, dim=[2, 3]) 
        x = self.classifier(x)
        return x

# --------- Model Manager ---------

class ModelManager:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = ["glioma", "meningioma", "notumor", "pituitary"]
        self.model = None
        self.model_source = "Not loaded"
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.load_model()
    
    def load_model(self):
        """Load model from Hugging Face Hub"""
        try:
            logger.info(f"Loading model from Hugging Face Hub: {config.MODEL_REPO_ID}")
            
            # Create cache directory if it doesn't exist
            os.makedirs(config.CACHE_DIR, exist_ok=True)
            
            # Download model from Hugging Face Hub
            model_path = hf_hub_download(
                repo_id=config.MODEL_REPO_ID,
                filename=config.MODEL_FILENAME,
                cache_dir=config.CACHE_DIR,
                force_download=False,  # Use cache if available
                resume_download=True
            )
            
            logger.info(f"Model downloaded to: {model_path}")
            
            # Initialize model architecture
            self.model = Xception_CBAM(num_classes=4)
            
            # Load model weights
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    # Checkpoint with state_dict
                    state_dict = checkpoint['state_dict']
                    # Remove 'module.' prefix if present (for DataParallel/DPT)
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                    self.model.load_state_dict(state_dict)
                elif 'model' in checkpoint:
                    # Checkpoint with model key
                    self.model.load_state_dict(checkpoint['model'])
                else:
                    # Assume it's the state_dict itself
                    self.model.load_state_dict(checkpoint)
            else:
                # Assume it's the model object itself
                self.model = checkpoint
            
            # Set model to evaluation mode
            self.model.eval()
            self.model = self.model.to(self.device)
            
            # Verify model works with a dummy input
            self._verify_model()
            
            self.model_source = f"Hugging Face Hub: {config.MODEL_REPO_ID}"
            logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            # Create dummy model for fallback (for testing)
            logger.warning("Creating dummy model for fallback")
            self.model = Xception_CBAM(num_classes=4)
            self.model.eval()
            self.model = self.model.to(self.device)
            self.model_source = "Dummy Model (Fallback)"
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load model: {str(e)}"
            )
    
    def _verify_model(self):
        """Verify model can make predictions"""
        try:
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
            with torch.no_grad():
                output = self.model(dummy_input)
                probabilities = torch.softmax(output, dim=1)
                _, predicted_class = torch.max(probabilities, 1)
            
            logger.info("Model verification successful")
            return True
        except Exception as e:
            logger.error(f"Model verification failed: {str(e)}")
            raise
    
    def preprocess_image(self, image_bytes: bytes):
        """Preprocess uploaded image"""
        try:
            # Open image from bytes
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Apply transformations
            image_tensor = self.transform(image).unsqueeze(0)
            return image_tensor.to(self.device)
            
        except Exception as e:
            logger.error(f"Image preprocessing failed: {str(e)}")
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image file: {str(e)}"
            )
    
    def predict(self, image_bytes: bytes):
        """Make prediction on image"""
        try:
            if self.model is None:
                raise Exception("Model not loaded")
            
            # Preprocess image
            image_tensor = self.preprocess_image(image_bytes)
            
            # Make prediction
            with torch.no_grad():
                output = self.model(image_tensor)
                probabilities = torch.softmax(output, dim=1)
                confidence, predicted_class = torch.max(probabilities, 1)
                
                predicted_class = predicted_class.item()
                confidence = confidence.item()
                
                # Prepare probabilities dictionary
                probs_dict = {
                    self.classes[i]: round(float(probabilities[0][i].item() * 100), 2)
                    for i in range(len(self.classes))
                }
                
                return {
                    'success': True,
                    'prediction': self.classes[predicted_class],
                    'confidence': round(float(confidence * 100), 2),
                    'probabilities': probs_dict,
                    'class_name': self.classes[predicted_class],
                    'message': 'Prediction successful',
                    'model_info': {
                        'source': self.model_source,
                        'device': str(self.device),
                        'classes': self.classes
                    }
                }
                
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail=f"Prediction failed: {str(e)}"
            )

# Initialize model manager
model_manager = ModelManager()

# --------- API Endpoints ---------

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Brain Tumor Classification API",
        "version": "2.0.0",
        "docs": "/docs",
        "endpoints": {
            "health": "/api/health",
            "predict": "/api/predict",
            "predict_form": "/api/predict/form"
        },
        "model": config.MODEL_REPO_ID
    }

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model": "Xception-CBAM Brain Tumor Classifier",
        "device": str(model_manager.device),
        "classes": model_manager.classes,
        "environment": config.ENVIRONMENT,
        "model_source": model_manager.model_source,
        "api_version": "2.0.0"
    }

@app.post("/api/predict", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(..., description="Brain MRI image file (JPEG, PNG)"),
):
    """
    Predict brain tumor type from uploaded image
    
    - **file**: Image file (JPEG or PNG format)
    - **Returns**: Prediction results with confidence scores
    """
    try:
        # Validate file
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail="File must be an image (JPEG or PNG)"
            )
        
        # Read file content
        contents = await file.read()
        
        # Validate file size
        if len(contents) > config.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {config.MAX_FILE_SIZE // (1024*1024)}MB"
            )
        
        # Make prediction
        result = model_manager.predict(contents)
        
        logger.info(f"Prediction completed for file: {file.filename}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )

@app.post("/api/predict/form")
async def predict_image_form(
    file: UploadFile = File(...),
):
    """
    Alternative endpoint for form-based submissions
    """
    return await predict_image(file)

@app.get("/api/classes")
async def get_classes():
    """Get list of available classes"""
    return {
        "success": True,
        "classes": model_manager.classes,
        "count": len(model_manager.classes)
    }

@app.get("/api/model/info")
async def get_model_info():
    """Get model information"""
    return {
        "success": True,
        "model": {
            "name": "Xception-CBAM",
            "repo_id": config.MODEL_REPO_ID,
            "filename": config.MODEL_FILENAME,
            "source": model_manager.model_source,
            "device": str(model_manager.device),
            "input_size": "224x224",
            "channels": 3,
            "classes": model_manager.classes
        },
        "api": {
            "version": "2.0.0",
            "max_file_size_mb": config.MAX_FILE_SIZE // (1024*1024),
            "environment": config.ENVIRONMENT
        }
    }

# --------- Error Handlers ---------

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    logger.warning(f"HTTP Exception: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "message": "Request failed",
            "status_code": exc.status_code
        }
    )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handle global exceptions"""
    logger.error(f"Global exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "message": str(exc) if config.DEBUG else "An unexpected error occurred"
        }
    )

# --------- Startup/Shutdown Events ---------

@app.on_event("startup")
async def startup_event():
    """Startup event handler"""
    logger.info("=" * 50)
    logger.info("Brain Tumor Classification API Starting...")
    logger.info(f"Environment: {config.ENVIRONMENT}")
    logger.info(f"Device: {model_manager.device}")
    logger.info(f"Model Source: {model_manager.model_source}")
    logger.info(f"API Version: 2.0.0")
    logger.info(f"Server: {config.HOST}:{config.PORT}")
    logger.info("=" * 50)

@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event handler"""
    logger.info("API shutting down...")

# --------- Main Execution ---------

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=config.HOST,
        port=config.PORT,
        log_level="info" if config.DEBUG else "warning"
    )