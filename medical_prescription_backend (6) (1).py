from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import json
import logging
from datetime import datetime, timedelta
import requests
import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import sqlite3
from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
import numpy as np
from werkzeug.utils import secure_filename
import base64
import hashlib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configuration
class Config:
    IBM_WATSON_API_KEY = os.getenv('IBM_WATSON_API_KEY', 'your-watson-api-key')
    IBM_WATSON_URL = os.getenv('IBM_WATSON_URL', 'https://api.us-south.natural-language-understanding.watson.cloud.ibm.com/instances/your-instance-id')
    HUGGING_FACE_API_KEY = os.getenv('HUGGING_FACE_API_KEY', 'your-huggingface-api-key')
    DATABASE_PATH = 'medical_verification.db'
    UPLOAD_FOLDER = 'uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config.from_object(Config)

# Data Models
@dataclass
class Medication:
    name: str
    dosage: str
    frequency: str
    duration: str
    route: str = "oral"

@dataclass
class Patient:
    id: str
    name: str
    age: int
    weight: Optional[float]
    allergies: List[str]
    medical_conditions: List[str]

@dataclass
class Prescription:
    id: str
    patient_id: str
    doctor_id: str
    medications: List[Medication]
    date_issued: datetime
    diagnosis: str
    notes: Optional[str] = None

@dataclass
class VerificationResult:
    is_valid: bool
    confidence_score: float
    warnings: List[str]
    errors: List[str]
    drug_interactions: List[str]
    dosage_recommendations: List[str]

# Database Setup
def init_database():
    """Initialize SQLite database for storing verification data"""
    conn = sqlite3.connect(Config.DATABASE_PATH)
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS prescriptions (
            id TEXT PRIMARY KEY,
            patient_id TEXT,
            doctor_id TEXT,
            prescription_data TEXT,
            verification_result TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS drug_interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            drug_a TEXT,
            drug_b TEXT,
            interaction_severity TEXT,
            description TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS medication_database (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            generic_name TEXT,
            drug_class TEXT,
            contraindications TEXT,
            side_effects TEXT,
            dosage_forms TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

# IBM Watson NLU Service
class WatsonNLUService:
    def __init__(self):
        authenticator = IAMAuthenticator(Config.IBM_WATSON_API_KEY)
        self.nlu = NaturalLanguageUnderstandingV1(
            version='2022-04-07',
            authenticator=authenticator
        )
        self.nlu.set_service_url(Config.IBM_WATSON_URL)
    
    def analyze_prescription_text(self, text: str) -> Dict:
        """Analyze prescription text for entities and sentiments"""
        try:
            response = self.nlu.analyze(
                text=text,
                features={
                    'entities': {
                        'model': 'medical-entities'
                    },
                    'keywords': {
                        'limit': 10
                    },
                    'sentiment': {}
                }
            ).get_result()
            return response
        except Exception as e:
            logger.error(f"Watson NLU analysis error: {str(e)}")
            return {}

# Hugging Face Models Service
class HuggingFaceService:
    def __init__(self):
        self.api_key = Config.HUGGING_FACE_API_KEY
        self.base_url = "https://api-inference.huggingface.co/models/"
        
        # Load local models for faster inference
        self.drug_classifier = pipeline(
            "text-classif