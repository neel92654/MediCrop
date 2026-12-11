"""
Flask API for Plant Health Detection System
Provides REST endpoints for disease and pest prediction
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import json
import numpy as np
import requests
from werkzeug.utils import secure_filename
import tensorflow as tf
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Import custom modules
import config
from preprocessing import preprocess_single_image
from model import estimate_severity

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# Configuration
UPLOAD_FOLDER = os.path.join(config.BASE_DIR, 'uploads')
FRONTEND_DIR = os.path.join(config.BASE_DIR, 'frontend')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create upload directory
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global variables for model and class mapping
model = None
class_mapping = None
class_names = None

# Initialize Groq client
groq_client = None
try:
    groq_api_key = os.getenv('GROQ_API_KEY')
    if groq_api_key:
        groq_client = Groq(api_key=groq_api_key)
        print("✅ Groq AI client initialized")
    else:
        print("⚠️  GROQ_API_KEY not found in .env file")
except Exception as e:
    print(f"⚠️  Failed to initialize Groq client: {e}")


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def download_model_if_needed(model_path):
    """Download model from MODEL_URL if not present locally."""
    if os.path.exists(model_path):
        return True
    if not config.MODEL_URL:
        return False

    tmp_path = f"{model_path}.tmp"
    try:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        print(f"Downloading model from MODEL_URL to {model_path}...")
        with requests.get(config.MODEL_URL, stream=True, timeout=(15, 300)) as resp:
            resp.raise_for_status()
            with open(tmp_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if os.path.getsize(tmp_path) == 0:
            raise ValueError("Downloaded model file is empty")
        os.replace(tmp_path, model_path)
        print("✅ Model downloaded successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to download model from MODEL_URL: {e}")
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False


def load_model_and_mappings():
    """Load trained model and class mappings"""
    global model, class_mapping, class_names
    
    try:
        # Load model
        model_path = config.MODEL_SAVE_PATH
        if not os.path.exists(model_path):
            # Try .keras format as fallback
            keras_path = model_path.replace('.h5', '.keras')
            if os.path.exists(keras_path):
                model_path = keras_path
            else:
                download_model_if_needed(model_path)

        if not os.path.exists(model_path):
            print(f"❌ Model file not found at: {model_path}")
            return False
        
        print(f"Loading model from: {model_path}")
        model = tf.keras.models.load_model(model_path, compile=False)
        print("✅ Model loaded successfully")
        
        # Load class mapping (prefer class_indices.json if output dimension matches it better)
        with open(config.CLASS_MAPPING_PATH, 'r') as f:
            class_mapping = json.load(f)

        num_outputs = model.output_shape[-1] if hasattr(model, 'output_shape') and model.output_shape else None
        if num_outputs and len(class_mapping) != num_outputs and os.path.exists(config.CLASS_INDICES_PATH):
            with open(config.CLASS_INDICES_PATH, 'r') as f:
                indices_mapping = json.load(f)
            if len(indices_mapping) == num_outputs:
                class_mapping = indices_mapping
                print(f"ℹ️  Using class_indices.json ({len(class_mapping)} classes) to match model output shape")
        
        # Create class names list (sorted by index)
        class_names = [k for k, v in sorted(class_mapping.items(), key=lambda x: x[1])]
        
        print(f"✅ Loaded {len(class_names)} classes")
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return False


def predict_image(image_path):
    """
    Predict disease/pest from image
    
    Args:
        image_path: Path to image file
        
    Returns:
        dict: Prediction results
    """
    try:
        # Preprocess image
        img_array = preprocess_single_image(image_path, target_size=config.IMG_SIZE)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        
        # Get top prediction
        top_idx = np.argmax(predictions[0])
        top_confidence = float(predictions[0][top_idx])
        top_class = class_names[top_idx]
        
        # Get top 5 predictions
        top_5_idx = np.argsort(predictions[0])[-5:][::-1]
        top_5_predictions = [
            {
                'class': class_names[idx],
                'confidence': float(predictions[0][idx]),
                'confidence_percent': f"{float(predictions[0][idx]) * 100:.2f}%"
            }
            for idx in top_5_idx
        ]
        
        # Estimate severity
        severity = estimate_severity(top_confidence)
        
        # Determine category (plant disease vs pest)
        category = "pest" if "pest_" in top_class else "plant_disease"
        
        # Clean class name (remove pest_ prefix if present)
        display_class = top_class.replace("pest_", "").replace("_", " ").title()
        
        return {
            'success': True,
            'prediction': {
                'class': display_class,
                'raw_class': top_class,
                'category': category,
                'confidence': top_confidence,
                'confidence_percent': f"{top_confidence * 100:.2f}%",
                'severity': severity
            },
            'top_5_predictions': top_5_predictions,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }


def get_ai_recommendations(disease_name, crop_name, confidence):
    """
    Get AI-generated treatment recommendations using Groq
    
    Args:
        disease_name: Name of the detected disease
        crop_name: Type of crop
        confidence: Prediction confidence
        
    Returns:
        list: AI-generated recommendations or static fallback
    """
    # Static fallback recommendations
    static_recommendations = [
        {
            "title": "Consult Expert",
            "description": "Seek advice from agricultural extension services",
            "icon": "groups"
        },
        {
            "title": "Monitor Progress",
            "description": "Track disease progression daily",
            "icon": "visibility"
        }
    ]
    
    if not groq_client:
        return static_recommendations
    
    try:
        # Create prompt for Groq
        prompt = f"""You are an expert agricultural advisor. A farmer has detected {disease_name} on their {crop_name} crop with {confidence*100:.1f}% confidence.

Provide exactly 3 concise, actionable treatment recommendations. Each recommendation should be 1-2 sentences maximum.

Format your response as a JSON array with this exact structure:
[
  {{
    "title": "Short Action Title",
    "description": "Brief 1-2 sentence description",
    "icon": "medication_liquid" or "air" or "content_cut" or "water_drop" or "agriculture"
  }}
]

Only return the JSON array, nothing else."""
        
        # Call Groq API
        response = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert agricultural disease management advisor. Provide only JSON formatted responses."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model="llama-3.3-70b-versatile",  # Fast and capable model
            temperature=0.7,
            max_tokens=500
        )
        
        # Parse response
        ai_content = response.choices[0].message.content.strip()
        
        # Try to extract JSON if wrapped in markdown code blocks
        if "```json" in ai_content:
            ai_content = ai_content.split("```json")[1].split("```")[0].strip()
        elif "```" in ai_content:
            ai_content = ai_content.split("```")[1].split("```")[0].strip()
        
        recommendations = json.loads(ai_content)
        
        # Validate response is a list with expected structure
        if isinstance(recommendations, list) and len(recommendations) > 0:
            return recommendations
        else:
            return static_recommendations
            
    except Exception as e:
        print(f"⚠️  Groq API error: {e}")
        return static_recommendations


# ==================== API ENDPOINTS ====================

@app.route('/', methods=['GET'])
def home():
    """Serve frontend landing page for browsers, or API documentation JSON for API clients"""
    if 'text/html' in request.headers.get('Accept', '') and os.path.exists(os.path.join(FRONTEND_DIR, 'first.html')):
        return send_from_directory(FRONTEND_DIR, 'first.html')

    return jsonify({
        'service': 'Plant Health Detection API',
        'version': '1.0.0',
        'status': 'running',
        'model_loaded': model is not None,
        'total_classes': len(class_names) if class_names else 0,
        'endpoints': {
            'health': '/health',
            'predict': '/predict (POST)',
            'classes': '/classes',
            'info': '/info'
        }
    })


@app.route('/<path:filename>', methods=['GET'])
def serve_frontend_assets(filename):
    """Serve frontend HTML/JS/image assets when deployed as a unified service"""
    allowed_frontend_files = {'first.html', 'second.html', 'last.html', 'load_results.js', 'leaf-disease.jpg'}
    if filename in allowed_frontend_files and os.path.exists(os.path.join(FRONTEND_DIR, filename)):
        return send_from_directory(FRONTEND_DIR, filename)
    return jsonify({
        'success': False,
        'error': 'Endpoint not found. See / for available endpoints.'
    }), 404


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/classes', methods=['GET'])
def get_classes():
    """Get all available classes"""
    if class_names is None:
        return jsonify({'error': 'Model not loaded'}), 503
    
    return jsonify({
        'total_classes': len(class_names),
        'classes': class_names
    })


@app.route('/info', methods=['GET'])
def get_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 503
    
    return jsonify({
        'model': {
            'name': 'Plant Health Detection - ResNet50',
            'version': '1.0.0',
            'architecture': 'ResNet50 Transfer Learning',
            'total_classes': len(class_names),
            'input_size': f"{config.IMG_HEIGHT}x{config.IMG_WIDTH}",
            'severity_thresholds': config.SEVERITY_THRESHOLDS
        }
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict disease/pest from uploaded image
    
    Request:
        - Method: POST
        - Content-Type: multipart/form-data
        - Body: image file with key 'image'
        
    Response:
        {
            "success": true,
            "prediction": {
                "class": "Tomato Early Blight",
                "category": "plant_disease",
                "confidence": 0.95,
                "confidence_percent": "95.00%",
                "severity": "Mild/Minor"
            },
            "top_5_predictions": [...],
            "timestamp": "2026-02-07T09:25:00"
        }
    """
    # Check if model is loaded
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Please contact administrator.'
        }), 503
    
    # Check if image is in request
    if 'image' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No image file provided. Please upload an image with key "image".'
        }), 400
    
    file = request.files['image']
    
    # Check if filename is empty
    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'Empty filename.'
        }), 400
    
    # Check file extension
    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': f'Invalid file type. Allowed types: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400
    
    filepath = None
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        result = predict_image(filepath)
        
        # Add AI recommendations if prediction successful
        if result['success']:
            disease_name = result['prediction']['class']
            crop_name = result['prediction']['raw_class'].split('___')[0] if '___' in result['prediction']['raw_class'] else 'Unknown'
            confidence = result['prediction']['confidence']
            
            # Get AI recommendations
            ai_recommendations = get_ai_recommendations(disease_name, crop_name, confidence)
            result['recommendations'] = ai_recommendations
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500
    finally:
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                pass


# ==================== ERROR HANDLERS ====================

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({
        'success': False,
        'error': f'File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB'
    }), 413


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found. See / for available endpoints.'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        'success': False,
        'error': 'Internal server error.'
    }), 500


# Load model on module import so WSGI servers (e.g., gunicorn on Render) initialize it
load_model_and_mappings()


# ==================== MAIN ====================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🌱 PLANT HEALTH DETECTION API")
    print("="*60)

    if model is not None or load_model_and_mappings():
        print("\n✅ API ready to serve predictions")
        print(f"📊 Total classes: {len(class_names)}")
        print(f"🔧 Upload folder: {UPLOAD_FOLDER}")
        print("\n" + "="*60)
        print("Starting Flask server...")
        print("="*60 + "\n")

        port = int(os.environ.get('PORT', 5000))
        app.run(
            host='0.0.0.0',  # Accessible from network
            port=port,
            debug=False  # Set to False in production
        )
    else:
        print("\n❌ Failed to load model. Please provide MODEL_PATH/MODEL_URL or train locally.")
        print("   Run: python train.py")
