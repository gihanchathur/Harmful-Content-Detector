from flask import Flask, request, jsonify
import cv2
import numpy as np
import os
import pytesseract
import re
from werkzeug.utils import secure_filename
from craft_text_detector import Craft
from io import BytesIO
import uuid
import joblib
import json
from nltk.tokenize import word_tokenize
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
import emoji
import re
import unicodedata
import sys
import pickle
import pandas as pd
import string
from bs4 import BeautifulSoup
from tensorflow.keras.metrics import Precision, Recall

from craft_text_detector import craft_utils
def _safe_adjust(polys, ratio_w, ratio_h, ratio_net=2):
    polys = [p for p in polys if p is not None and len(p) >= 4]
    if not polys:
        return []
    polys = np.array(polys, dtype=np.float32)
    polys *= np.array([ratio_w * ratio_net, ratio_h * ratio_net])
    return polys

craft_utils.adjustResultCoordinates = _safe_adjust


app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

SCALE_FACTOR = 2

# Hate Speech Detection Model Paths
STOPWORDS_PATH = "hate-speech-detection/StopWords_425.txt"
SUFFIXES_PATH = "hate-speech-detection/Suffixes-413.txt"
HATE_SPEECH_MODEL_PATH = "hate-speech-detection/tuned_model.h5"
# HATE_SPEECH_MODEL_PATH = "../resources-hate-speech/model_after_evaluation/enhanced_fasttext_hate_speech_model.h5"
HATE_SPEECH_TOKENIZER_PATH = "hate-speech-detection/tokenizer.pkl" 
# HATE_SPEECH_TOKENIZER_PATH = "../resources-hate-speech/model_after_evaluation/enhanced_model_tokenizer.pkl"
# Racism Detection Model Paths
RACISM_MODEL_PATH = "racism-detection/resources/MODELS/newest/bidirectional_lstm_fasttext_model(1).h5"
RACISM_TOKENIZER_PATH = "racism-detection/tokenizer2500.pickle"

# Body Shaming Detection Model Paths
BODY_SHAMING_MODEL_PATH = "body-shaming-detection/body_shaming_bilstm_model.h5"
BODY_SHAMING_TOKENIZER_PATH = "body-shaming-detection/tokenizer.pickle"
BODY_SHAMING_LABEL_ENCODER_PATH = "body-shaming-detection/label_encoder.pickle"

# Text Preprocessing Resources
REPLACEMENTS_PATH = "body-shaming-detection/replacements.txt"
WORDS_LIST_PATH = "body-shaming-detection/words.csv"

DETECTION_THRESHOLD = 0.3

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Set environment variable to fix potential library conflict
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Load hate speech detection model
try:
    loaded_model = load_model(HATE_SPEECH_MODEL_PATH)
    print("Successfully loaded hate speech detection model")
except Exception as e:
    print(f"Error loading hate speech model: {str(e)}")
    loaded_model = None

# Load body shaming detection model and resources
try:
    body_shaming_model = load_model(BODY_SHAMING_MODEL_PATH,
                                   custom_objects={'Precision': Precision(), 'Recall': Recall()})
    
    with open(BODY_SHAMING_TOKENIZER_PATH, "rb") as handle:
        body_shaming_tokenizer = pickle.load(handle)
    
    with open(BODY_SHAMING_LABEL_ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    
    print("Successfully loaded body shaming detection model and resources")
except Exception as e:
    print(f"Error loading body shaming model: {str(e)}")
    body_shaming_model = None
    body_shaming_tokenizer = None
    label_encoder = None

# Load words list for preprocessing
try:
    words_df = pd.read_csv(WORDS_LIST_PATH, usecols=[0], header=None, encoding='utf-8')
    words_list = words_df[0].values.tolist()
    print("Successfully loaded words list")
except Exception as e:
    print(f"Error loading words list: {str(e)}")
    words_list = []

def preporocessingText(sentence):
    """Clean HTML tags and non-alphabetical characters"""
    cleaner_htmlTags = re.compile('<.*?>|&([a-z0-9]+|#[0-9]{1,6}|#x[0-9a-f]{1,6});')
    cleantext_htmltags = re.sub(cleaner_htmlTags, '', sentence).lower()  
    cleantext_NonAlp = re.compile(u'[^\u0061-\u007A|^\u0D80-\u0DFF|^\u0030-\u0039]', re.UNICODE)
    cleantext_finalText = re.sub(cleantext_NonAlp, ' ', cleantext_htmltags).strip(" ")
    return cleantext_finalText

def load_sinhala_stopwords(filepath):
    """Load Sinhala stop words list"""
    with open(filepath, mode="r", encoding="utf-16") as f:
        return [line.split()[0] for line in f if line.strip()]

def remove_stopwords_input_sentence(sentence, stopwords_list):
    """Remove stop words from sentence"""
    tokens = word_tokenize(sentence)
    cleaned_tokens = [word for word in tokens if word not in stopwords_list]
    return " ".join(cleaned_tokens)

def isSuffix(suffix, word):
    """Check if one string is suffix of another"""
    return word.endswith(suffix)

def removeSuffix(word, suffix):
    """Remove the suffix from the word"""
    return word[:len(word) - len(suffix)]

def stem_sentence(sentence, suffixes):
    """Apply stemming to a sentence"""
    sentence_tokens = word_tokenize(sentence)
    stems = []
    for word in sentence_tokens:
        stem_found = False
        for suf in suffixes:
            if isSuffix(suf.strip(), word.strip()):
                stem = removeSuffix(word.strip(), suf.strip())
                stems.append(stem)
                stem_found = True
                break
        if not stem_found:
            stems.append(word)
    return ' '.join(stems)

def preprocess_single_sentence(sentence):
    """Complete preprocessing pipeline for a single sentence"""
    # Load resources using the defined paths
    sinhala_stop_words = load_sinhala_stopwords(STOPWORDS_PATH)
    with open(SUFFIXES_PATH, mode="r", encoding="utf-16") as f:
        sinhala_suffixes = [suf.strip().split()[0] for suf in f]
    
    # Apply preprocessing steps
    preprocessed_sentence = preporocessingText(sentence)
    cleaned_sentence = remove_stopwords_input_sentence(preprocessed_sentence, sinhala_stop_words)
    stemmed_sentence = stem_sentence(cleaned_sentence, sinhala_suffixes)
    
    return stemmed_sentence

def predict_hate_speech(text):
    """Predict if text contains hate speech"""
    if loaded_model is None:
        print("Model not loaded")
        return None
    
    try:
        # Preprocess the text
        preprocessed_text = preprocess_single_sentence(text)
        # print("Preprocessed Text:", preprocessed_text)
        # Skip if text is empty after preprocessing
        if not preprocessed_text.strip():
            print("Empty text after preprocessing")
            return 0  # Treat empty text as non-hate
        
        MAX_LEN = 61
        
        # Load tokenizer using the defined path
        import pickle
        try:
            with open(HATE_SPEECH_TOKENIZER_PATH, 'rb') as f:
                tokenizer = pickle.load(f)
                print("Successfully loaded tokenizer using pickle")
        except Exception as e:
            print(f"Error loading tokenizer: {str(e)}")
            return None
            
        # Tokenize and pad the text
        tokenized_sentence = tokenizer.texts_to_sequences([preprocessed_text])
        padded_sentence = pad_sequences(tokenized_sentence, maxlen=MAX_LEN)
        
        # Make prediction
        prediction = loaded_model.predict(padded_sentence, verbose=0)[0][0]  
        label = 'Hate' if prediction >= DETECTION_THRESHOLD else 'Not Hate'
        
        # Convert to binary prediction (0 or 1)
        return label, prediction
        
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return None

def predict_racism(text):
    import pickle
    from tensorflow.keras.metrics import Precision, Recall
    
    preprocessed_text_racism = preprocess_text(text)
    
    # Load model and tokenizer using the defined paths
    model = load_model(RACISM_MODEL_PATH, custom_objects={'Precision': Precision(), 'Recall': Recall()})

    with open(RACISM_TOKENIZER_PATH, "rb") as handle:
        tokenizer = pickle.load(handle)

    # Preprocess: tokenize and pad
    seq = tokenizer.texts_to_sequences([preprocessed_text_racism])
    padded = pad_sequences(seq, maxlen=50, padding='post', truncating='post')

    # Predict
    pred_prob = model.predict(padded)[0][0]
    label = 'Racist' if pred_prob > 0.5 else 'Neutral'

    return label, float(pred_prob)

def load_replacements(file_path):
    replacements = {}
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            parts = line.strip().split(":")
            if len(parts) == 2:
                standard = parts[0].strip()
                variations = [v.strip() for v in parts[1].split(",")]
                replacements[standard] = variations

    return replacements

def predict_body_shaming(text_raw):
    """Predict if text contains body shaming"""
    if body_shaming_model is None or body_shaming_tokenizer is None:
        print("Body shaming model not loaded")
        return None, None
    
    try:
        # --- Preprocessing ---
        html_cleaned = remove_html_elements(text_raw)
        special_cleaned = remove_special_characters(html_cleaned, words_list)
        preprocessed = preprocess_text(special_cleaned)
        cleaned_text = remove_nonword_entries(preprocessed)

        # --- Tokenize + pad ---
        seq = body_shaming_tokenizer.texts_to_sequences([cleaned_text])
        padded = pad_sequences(seq, maxlen=50, padding='post')

        # --- Extract features ---
        features = extract_body_shaming_features(cleaned_text)
        feature_values = np.array([list(features.values())], dtype=np.float32)
        print(feature_values)

        # --- Predict ---
        pred_prob = body_shaming_model.predict({
            'text_input': padded,
            'features_input': feature_values
        })[0][0]

        # --- Interpret ---
        threshold = 0.5
        label = "yes" if pred_prob >= threshold else "no"
        return label, float(pred_prob)
        
    except Exception as e:
        print(f"Error during body shaming prediction: {str(e)}")
        return None, None


def preprocess_image(image):
    """Preprocess the image for better OCR results"""
    # Step 1: Upscale the image
    scale_factor = SCALE_FACTOR
    width = int(image.shape[1] * scale_factor)
    height = int(image.shape[0] * scale_factor)
    upscaled_image = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)

    # Step 2: Denoise the image
    denoised = cv2.fastNlMeansDenoisingColored(upscaled_image, None, 10, 10, 7, 21)

    # Step 3: Sharpen the image
    sharpen_kernel = np.array([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]])
    sharpened = cv2.filter2D(denoised, -1, sharpen_kernel)

    return upscaled_image, sharpened

def extract_text_from_image(image_path):
    """Process the image and extract text using the pipeline"""
    # Generate unique ID for this processing session
    process_id = str(uuid.uuid4())
    output_dir = os.path.join(OUTPUT_FOLDER, process_id)
    preprocessed_dir = os.path.join(output_dir, 'preprocessed')
    os.makedirs(preprocessed_dir, exist_ok=True)

    # Read the original image
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise ValueError("Could not read the image file")

    # Preprocess the image
    upscaled_image, preprocessed_image = preprocess_image(original_image)

    # Initialize Craft for text detection
    craft = Craft(output_dir=output_dir, crop_type="poly", cuda=False)

    # Detect text regions
    prediction_result = craft.detect_text(preprocessed_image)
    boxes = prediction_result["boxes"]

    # Convert boxes to a more manageable format for sorting
    box_info = []
    for box in boxes:
        x_coords = box[:, 0]
        y_coords = box[:, 1]
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        box_info.append({
            'box': box,
            'x_min': x_min,
            'x_max': x_max,
            'y_min': y_min,
            'y_max': y_max
        })
    
    # Sort primarily by vertical position (top to bottom using y_min)
    # Then for boxes with similar vertical positions, sort by horizontal position (left to right using x_min)
    box_info.sort(key=lambda b: (b['y_min'], b['x_min']))
    
    full_sentence_parts = []
    extracted_texts = []
    
    # Process each detected text region in sorted order
    for i, info in enumerate(box_info):
        try:
            x_min, x_max = info['x_min'], info['x_max']
            y_min, y_max = info['y_min'], info['y_max']
            
            # Extract text region from the upscaled image
            crop = upscaled_image[y_min:y_max, x_min:x_max]
            
            if crop.size == 0:
                continue

            # Grayscale conversion
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


            # Otsu thresholding
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

            # Add white border
            bordered = cv2.copyMakeBorder(binary, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)

            # Save the bordered image
            bordered_path = os.path.join(preprocessed_dir, f"bordered_{i}.png")
            cv2.imwrite(bordered_path, bordered)

            # OCR
            text = pytesseract.image_to_string(bordered, lang='sin', config='--psm 6').strip()

            # Clean the text
            text = re.sub(r'[^\u0D80-\u0DFF\s]', '', text)
            text = re.sub(r'\s+', ' ', text).strip()

            if text:
                # Predict hate speech for this text block
                # is_hate_speech = predict_hate_speech(text)
                
                extracted_texts.append({
                    'text': text,
                    # 'is_hate_speech': is_hate_speech,
                    'coordinates': {
                        'x_min': x_min,
                        'x_max': x_max,
                        'y_min': y_min,
                        'y_max': y_max
                    }              
                })
                full_sentence_parts.append(text)

        except Exception as e:
            print(f"Error processing crop {i}: {str(e)}")

    # Combine all text parts into a full sentence
    full_sentence = ' '.join(full_sentence_parts)
    # print("Full Sentence:", full_sentence)
    # Predict hate speech for the full sentence
    full_sentence_hate_prediction,probability = predict_hate_speech(full_sentence)
    print("Text:",full_sentence)

    return {
        'full_text': full_sentence,
        'is_hate_speech': full_sentence_hate_prediction,
        'text_blocks': extracted_texts,
        'process_id': process_id,
        'probability': float(probability)
    } 

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/detect-hate-speech-image', methods=['POST'])
def extract_text():
    """API endpoint for text extraction"""
    # Check if file was uploaded
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    # Check if file has an allowed extension
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    
    try:
        # Save the uploaded file temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # Process the image and extract text
        result = extract_text_from_image(filepath)

        # Clean up: remove the temporary file
        os.remove(filepath)

        return jsonify(result), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500
   
     
@app.route('/detect-hate-speech-text', methods=['POST'])
def detect_hate_speech_text():
    """API endpoint for direct text hate speech detection"""
    
    # Check if text is provided in form data
    if 'text' not in request.form:
        return jsonify({
            'success': False,
            'error': 'No text provided in form data',
            'data': None
        }), 400
    
    text = request.form['text']
    
    if not text or not text.strip():
        return jsonify({
            'success': False,
            'error': 'Text cannot be empty',
            'data': None
        }), 400
        
    try:
        # Get hate speech prediction
        prediction, probability = predict_hate_speech(text)
        
        if prediction is None:
            return jsonify({
                'success': False,
                'error': 'Prediction service unavailable',
                'data': None
            }), 503
        
        # Prepare response matching frontend expectations
        response_data = {
            'isHateSpeech': 'yes' if prediction == 'Hate' else 'no',
            'full_text': text,
            'probability': float(probability)
        } 
        
        return jsonify(response_data), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'data': None
        }), 500
        
@app.route('/detect-racism-text', methods=['POST'])
def detect_racism_text():
    """API endpoint for direct text racism detection"""

    # Check if text is provided in form data
    if 'text' not in request.form:
        return jsonify({
            'success': False,
            'error': 'No text provided in form data',
            'data': None
        }), 400
    
    text = request.form['text']
    
    if not text or not text.strip():
        return jsonify({
            'success': False,
            'error': 'Text cannot be empty',
            'data': None
        }), 400
        
    try:
        # Get racism prediction - returns tuple (label, probability)
        prediction, probability = predict_racism(text)
        
        if prediction is None:
            return jsonify({
                'success': False,
                'error': 'Prediction service unavailable',
                'data': None
            }), 503
        
        # Prepare response with probability included
        response_data = {
            'isRacism': 'yes' if prediction == 'Racist' else 'no',
            'full_text': text,
            'probability': probability,  # Add the probability value
        } 
        
        return jsonify(response_data), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'data': None
        }), 500



# Preprocessing function for Racism Detection Module

# Sinhala script definitions
sinhalese_chars = [
    "අ", "ආ", "ඇ", "ඈ", "ඉ", "ඊ",
    "උ", "ඌ", "ඍ", "ඎ", "ඏ", "ඐ",
    "එ", "ඒ", "ඓ", "ඔ", "ඕ", "ඖ",
    "ං", "ඃ",
    "ක", "ඛ", "ග", "ඝ", "ඞ", "ඟ",
    "ච", "ඡ", "ජ", "ඣ", "ඤ", "ඥ", "ඦ",
    "ට", "ඨ", "ඩ", "ඪ", "ණ", "ඬ",
    "ත", "ථ", "ද", "ධ", "න", "ඳ",
    "ප", "ඵ", "බ", "භ", "ම", "ඹ",
    "ය", "ර", "ල", "ව",
    "ශ", "ෂ", "ස", "හ", "ළ", "ෆ",
    "෴", "\u200d"
]

sinhalese_vowel_signs = ["්", "ා", "ැ", "ෑ", "ි", "ී", "ු", "ූ", "ෘ", "ෙ", "ේ", "ෛ", "ො", "ෝ",
                         "ෞ", "ෟ", "ෲ", "ෳ", "ර්‍"]

vowel_sign_fix_dict = {
    "ෙ" + "්": "ේ", "්" + "ෙ": "ේ",
    "ෙ" + "ා": "ො", "ා" + "ෙ": "ො",
    "ේ" + "ා": "ෝ", "ො" + "්": "ෝ",
    "ෙෙ": "ෛ", "ෘෘ": "ෲ",
    "ෙ" + "ෟ": "ෞ", "ෟ" + "ෙ": "ෞ",
    "ි" + "ී": "ී", "ී" + "ි": "ී",
    "ේ" + "්": "ේ", "ේ" + "ෙ": "ේ",
    "ො" + "ා": "ො", "ො" + "ෙ": "ො",
    "ෝ" + "ා": "ෝ", "ෝ" + "්": "ෝ", "ෝ" + "ෙ": "ෝ", "ෝ" + "ේ": "ෝ", "ෝ" + "ො": "ෝ",
    "ෞ" + "ෟ": "ෞ", "ෞ" + "ෙ": "ෞ",
    "ො" + "ෟ": "ෞ", "ෟ" + "ො": "ෞ",
}

simplify_characters_dict = {
    "ඛ": "ක", "ඝ": "ග", "ඟ": "ග", "ඡ": "ච", "ඣ": "ජ", "ඦ": "ජ", "ඤ": "ඥ",
    "ඨ": "ට", "ඪ": "ඩ", "ණ": "න", "ඳ": "ද", "ඵ": "ප", "භ": "බ", "ඹ": "බ",
    "ශ": "ෂ", "ළ": "ල",
    "ආ": "අ", "ඈ": "ඇ", "ඊ": "ඉ", "ඌ": "උ", "ඒ": "එ", "ඕ": "ඔ",
    "ා": "", "ෑ": "ැ", "ී": "ි", "ූ": "ු", "ේ": "ෙ", "ෝ": "ො", "ෲ": "ෘ"
}

# Romanized Sinhala (Singlish) definitions
romanized_sinhala_vowels = ['a', 'aa', 'ae', 'aae', 'i', 'ii', 'u', 'uu', 'e', 'ee', 'o', 'oo']
romanized_sinhala_consonants = ['k', 'kh', 'g', 'gh', 'ng', 'c', 'ch', 'j', 'jh', 'ny', 't', 'th', 'd', 'dh', 'n',
                                'p', 'ph', 'b', 'bh', 'm', 'y', 'r', 'l', 'v', 'sh', 's', 'h']

simplify_romanized_dict = {
    'aa': 'a',  # Corresponds to ආ → අ
    'aae': 'ae',  # ඈ → ඇ
    'ii': 'i',  # ඊ → ඉ
    'uu': 'u',  # ඌ → උ
    'ee': 'e',  # ඒ → එ
    'oo': 'o',  # ඕ → ඔ
    'kh': 'k',  # ඛ → ක
    'gh': 'g',  # ඝ → ග
    'ch': 'c',  # ඡ → ච
    'jh': 'j',  # ඣ → ජ
    'th': 't',  # ථ/ඨ → ත/ට
    'dh': 'd',  # ධ/ඪ → ද/ඩ
    'ph': 'p',  # ඵ → ප
    'bh': 'b',  # භ → බ
    'sh': 's',  # ශ/ෂ → ස
    'ny': 'n',  # ඤ/ඥ → න
    'ng': 'n'   # ඞ/ඟ → න
}

# Language detection helper
def is_sinhala_script(text: str) -> bool:
    """Check if the text contains Sinhala script characters."""
    return any(char in sinhalese_chars for char in text)

# Sinhala script-specific functions
def is_sinhalese_letter(char: str) -> bool:
    return char in sinhalese_chars

def is_sinhalese_vowel(char: str) -> bool:
    return char in sinhalese_vowel_signs

def get_fixed_vowel(vowel: str) -> str:
    return vowel_sign_fix_dict.get(vowel, vowel)

def get_simplified_character(character: str) -> str:
    if len(character) != 1:
        raise TypeError("character should be a string with length 1")
    return simplify_characters_dict.get(character, character)

def simplify_sinhalese_text(text: str) -> str:
    modified_text = ""
    for c in text:
        modified_text += get_simplified_character(c)
    return modified_text

# Romanized Sinhala (Singlish)-specific functions
def is_romanized_vowel(token: str) -> bool:
    return token in romanized_sinhala_vowels

def is_romanized_consonant(token: str) -> bool:
    return token in romanized_sinhala_consonants

def get_simplified_romanized(token: str) -> str:
    return simplify_romanized_dict.get(token, token)


def simplify_romanized_sinhala(text: str) -> str:
    text = text.lower()
    for key, val in simplify_romanized_dict.items():
        text = re.sub(rf'\b{key}\b', val, text, flags=re.IGNORECASE)  # Replace full word match
        text = text.replace(key, val)            # Replace substrings too
    return text

# General preprocessing functions
def replace_url(text: str) -> str:
    return re.sub(r'(http://www\.|https://www\.|http://|https://)[a-z0-9]+([\-.]{1}[a-z0-9A-Z/]+)*', '', text)

def remove_retweet_state(text: str) -> str:
    return re.sub(r'RT @\w*: ', '', text)

def replace_mention(text: str) -> str:
    return re.sub(r'@\w*', '', text)

def set_spaces_among_emojis(text: str) -> str:
    modified_text = ""
    for c in text:
        modified_text += c
        if c in emoji.EMOJI_DATA:
            modified_text += " "
    return modified_text

def split_tokens(text: str) -> list:
    emojis = ''.join(emj for emj in emoji.EMOJI_DATA.keys())
    
    # Use a simpler, more maintainable approach
    # Split on whitespace, punctuation, numbers, and emojis
    pattern = r'[\s\W\d' + re.escape(emojis) + ']+'
    
    tokens = re.split(pattern, text)
    return [token for token in tokens if token.strip()]

# Combined stemming function for Sinhala script and romanized Sinhala
def stem_word(word: str) -> str:
    if len(word) < 4:
        return word
    # Sinhala script
    if word[-1] == 'ට':
            return word[:-1]
    if word[-1] == 'ද':
            return word[:-1]
    if word[-3:] == 'ටත්':
            return word[:-3]
    if word[-3:] == 'ෙක්':
            return word[:-3]
    if word[-1:] == 'ෙ':
            return word[:-1]
    if word[-2:] == 'ක්':
            return word[:-2]
    if word[-2:] == 'ගෙ':
            return word[:-2]
   # Romanized Sinhala
    if word[-2:] == 'ta':  # Corresponds to 'ට'
            return word[:-2]
    if word[-2:] == 'da':  # Corresponds to 'ද'
            return word[:-2]
    if word[-3:] == 'tat':  # Corresponds to 'ටත්'
            return word[:-3]
    if word[-2:] == 'ek':  # Corresponds to 'ෙක්'
            return word[:-2]
    if word[-1:] == 'e':   # Corresponds to 'ෙ'
            return word[:-1]
    if word[-1:] == 'k':   # Corresponds to 'ක්'
            return word[:-1]
    if word[-2:] == 'ge':  # Corresponds to 'ගෙ'
            return word[:-2]
    return word

# Main preprocessing function
def preprocess_text(text: str) -> str:
    # Step 1: Replace URLs
    text = replace_url(text)
    # Step 2: Remove retweet states
    text = remove_retweet_state(text)
    # Step 3: Replace mentions
    text = replace_mention(text)
    # Step 4: Set spaces among emojis
    text = set_spaces_among_emojis(text)

    # Step 5: Detect if text is in Sinhala script or romanized
    text = simplify_sinhalese_text(text)

    text = simplify_romanized_sinhala(text)

    # Step 6: Tokenize text
    tokens = split_tokens(text)
    # Step 7: Stem words based on whether it's script or romanized
    stemmed_tokens = [stem_word(token) for token in tokens]
    # Step 8: Join tokens back into a single string
    preprocessed_text = ' '.join(stemmed_tokens)
    return preprocessed_text

# racism detection preprocessing end


# Body shaming text preprocessing
import sys
import pickle
import sys,re


import numpy as np
import pandas as pd
import string
import json
import emoji
from bs4 import BeautifulSoup
# from flask import Flask, jsonify, request

#========= Remove HTML elements ============================================

#For simple text
def remove_html_elements(input_phrase):
    try:
        cleaned_phrase=BeautifulSoup(input_phrase,"html.parser").get_text()
        return cleaned_phrase
    except Exception as e:
        e = sys.exc_info()[1]
        full_error="remove_html_elements: "+str(e)+"\n"
        print(full_error)
        raise Exception(full_error)

#For data frame objects
def remove_html_elements_for_df(input_list_df):
    try:
        for i in range(len(input_list_df)):
            current_phase= input_list_df['text'].values[i]
            input_list_df['text'].values[i] =BeautifulSoup(current_phase,"html.parser").get_text()
        return input_list_df
    except Exception as e:
            e = sys.exc_info()[1]
            full_error="remove_html_elements_for_df: "+str(e)+"\n"
            raise Exception(full_error)




#========= < Remove Nonword parts > ============================================

#For dataframe objects
def remove_nonword_entries_for_df(input_df):
    try:
        nonword_entry_list=[]
        #Remove non words
        for i in range(len(input_df)):
            current_phrase= input_df['text'].values[i]
            #Then append back after checking for numerical values
            input_df['text'].values[i]=(' '.join([word for word in current_phrase.split() if word.isdigit()==False]))
        return input_df
    except Exception as e:
          e = sys.exc_info()[1]
          full_error="remove_nonword_entries_for_df: "+str(e)+"\n"
          raise Exception(full_error)

#For simple text
def remove_nonword_entries(chk_sentence):
    try:
        chk_sentence_nonword_filtered=(' '.join([word for word in chk_sentence.split() if word.isdigit()==False]))
        return chk_sentence_nonword_filtered
    except Exception as e:
         e = sys.exc_info()[1]
         full_error="remove_nonword_entries: "+str(e)+"\n"
         raise Exception(full_error)


#========= < Remove special characters > ============================================
#For simple text
def remove_special_characters(input_phrase, words_list):
    try:
        # Regular expression to remove punctuation
        regex = re.compile('[%s]' % re.escape(string.punctuation))

        cleaned_phrase = []

        # Tokenize and clean each word
        for split_phrase in input_phrase.split():
            # Remove specific unwanted elements like @mentions, #hashtags, URLs, etc.
            split_phrase = re.sub(r'@\w+', '', split_phrase)  # Remove mentions
            split_phrase = re.sub(r'#\w+', '', split_phrase)  # Remove hashtags
            split_phrase = re.sub(r'RT', '', split_phrase)    # Remove "RT"
            split_phrase = re.sub(r'&amp;', '', split_phrase) # Remove HTML entities
            split_phrase = re.sub(r'[0-9]+', '', split_phrase) # Remove numbers
            split_phrase = re.sub(r'//t.co/\w+', '', split_phrase) # Remove shortened URLs
            split_phrase = re.sub(r'w//', '', split_phrase)   # Remove unwanted "w//"
            split_phrase = re.sub(r'http\S+|www\.\S+', '', split_phrase)


            # Convert to lowercase
            split_phrase = split_phrase.lower()

            # Remove punctuation using regex (replace punctuation with space)
            split_phrase = regex.sub(' ', split_phrase).strip()

            # Add cleaned word if it’s not in the words_list
            if split_phrase and split_phrase not in words_list:
                cleaned_phrase.append(split_phrase)

        # Return cleaned sentence
        return ' '.join(cleaned_phrase)

    except Exception as e:
        full_error = "remove_special_characters: " + str(e) + "\n"
        raise Exception(full_error)

#For data frame
def remove_special_characters_for_df(input_list_df, words_list):
    try:
        # Regular expression to remove punctuation
        regex = re.compile('[%s]' % re.escape(string.punctuation))

        cleaned_list = []

        for i in range(len(input_list_df)):
            current_phrase = input_list_df['text'].values[i]
            cleaned_phrase = []

            # Tokenize and clean each word
            for split_phrase in current_phrase.split():
                # Remove specific unwanted elements like @mentions, #hashtags, URLs, etc.
                split_phrase = re.sub(r'@\w+', '', split_phrase)  # Remove mentions
                split_phrase = re.sub(r'#\w+', '', split_phrase)  # Remove hashtags
                split_phrase = re.sub(r'RT', '', split_phrase)    # Remove "RT"
                split_phrase = re.sub(r'&amp;', '', split_phrase) # Remove HTML entities
                split_phrase = re.sub(r'[0-9]+', '', split_phrase) # Remove numbers
                split_phrase = re.sub(r'//t.co/\w+', '', split_phrase) # Remove shortened URLs
                split_phrase = re.sub(r'w//', '', split_phrase)   # Remove unwanted "w//"
                split_phrase = re.sub(r'http\S+|www\.\S+', '', split_phrase)


                # Convert to lowercase
                split_phrase = split_phrase.lower()

                # Remove punctuation using regex
                split_phrase = regex.sub(' ', split_phrase)

                # Add cleaned word if it’s not in the words_list
                if split_phrase and split_phrase not in words_list:
                    cleaned_phrase.append(split_phrase)

            # Reassign the cleaned phrase to the DataFrame
            input_list_df['text'].values[i] = ' '.join(cleaned_phrase)

        return input_list_df

    except Exception as e:
        e = sys.exc_info()[1]
        full_error = "remove_special_characters_for_df: " + str(e) + "\n"
        raise Exception(full_error)

#========= < Remove special characters end > ============================================

#new handle different kind
#Emojis Removing

def split_tokens(text: str) -> list:
    # emojis = ''.join(emj for emj in emoji.EMOJI_DATA.keys())
    return [token for token in
            re.split(r'[.…,‌ ¸‚\"/|—¦”‘\'“’´!@#$%^&*+\-£?˜()\[\]{\}:;–Ê  �‪‬‏0123456789'  ']', text)
            if token != ""]


def stem_word(word: str) -> str:
    # Apply these rules only if word length is at least 5
    if len(word) > 4:
        if word[-2:] == 'ta':  # Corresponds to 'ට'
            return word[:-2]
        if word[-1:] == 't':
            return word[:-1]
        if word[-2:] == 'da':  # Corresponds to 'ද'
            return word[:-2]
        if word[-1:] == 'd':
            return word[:-1]
        if word[-3:] == 'taṭ':  # Corresponds to 'ටත්'
            return word[:-3]
        if word[-2:] == 'ek':  # Corresponds to 'ෙක්'
            return word[:-2]
        if word[-1:] == 'k':  # Corresponds to 'ක්'
            return word[:-1]
        if word[-2:] == 'ge':  # Corresponds to 'ගෙ'
            return word[:-2]
        if word[-2:] == 'ya':  # Corresponds to 'ය'
            return word[:-2]

    # Apply these rules if word length is at least 4
    if len(word) > 2:
        if word[-1] == 'ට':
            return word[:-1]
        if word[-2:] == 'යි':
            return word[:-2]
        if word[-1] == 'ද':
            return word[:-1]
        if word[-3:] == 'ටත්':
            return word[:-3]
        if word[-3:] == 'ෙක්':
            return word[:-3]
        if word[-2:] == 'ගෙ':
            return word[:-2]
        if word[-1:] == 'ෙ':
            return word[:-1]
        if word[-2:] == 'යා':
            return word[:-2]
        if word[-2:] == 'ක්':
            return word[:-2]

    return word



import re

def normalize_romanized_sinhala(text):

    # Mapping common phonetic variations
    # phonetic_map = {
    #     "aa": "a", "ae": "e", "ay": "ai",
    #     "ey": "e", "ii": "i", "oo": "u", "uu": "u",
    #     "th": "t", "dh": "d", "sh": "s",
    #     "ph": "p", "kh": "k", "gn": "g", "w":"v",
    # }
    phonetic_map = {
        "aa": "a","ii": "i", "oo": "u", "uu": "u",
        "th": "t", "dh": "d", "sh": "s",
        "ph": "p", "kh": "k", "gn": "g", "w":"v",
    }

    text = re.sub(r'(.)\1{2,}', r'\1\1', text)


    for key, value in phonetic_map.items():
        text = re.sub(re.escape(key), value, text, flags=re.IGNORECASE)

    # Ensure proper spacing by removing extra spaces between words
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def normalize_sinAndRomanSin_text(text, replacements):
    # Build mapping variation → standard
    variation_to_standard = {}
    for standard, variations in replacements.items():
        for variation in variations:
            variation_to_standard[variation.lower()] = standard

    # Sort variations by length (important!)
    sorted_variations = sorted(variation_to_standard.keys(), key=len, reverse=True)

    # Build ONE regex for all variations
    pattern = r'(^|\s|[.,;!?\"\'\u200C\u200D])(' + '|'.join(re.escape(v) for v in sorted_variations) + r')(?=\s|$|[.,;!?\"\'\u200C\u200D])'
    regex = re.compile(pattern, flags=re.IGNORECASE)

    # Replacement function
    def replace_fn(match):
        prefix = match.group(1)
        word = match.group(2)
        standard = variation_to_standard[word.lower()]
        return prefix + standard

    # Perform the replacement in one go
    text = regex.sub(replace_fn, text)

    return text




def load_replacements(file_path):
    replacements = {}
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            parts = line.strip().split(":")
            if len(parts) == 2:
                standard = parts[0].strip()
                variations = [v.strip() for v in parts[1].split(",")]
                replacements[standard] = variations

    return replacements


#-------------------------start:Simplify Sinhala--------------------

simplify_characters_dict = {
    # Consonant
    "ඛ": "ක",
    "ඝ": "ග",
    "ඟ": "ග",
    "ඡ": "ච",
    "ඣ": "ජ",
    "ඦ": "ජ",
    "ඤ": "ඥ",
    "ඨ": "ට",
    "ඪ": "ඩ",
    "ණ": "න",
    "ඳ": "ද",
    "ඵ": "ප",
    "භ": "බ",
    "ඹ": "බ",
    "ශ": "ෂ",
    "ළ": "ල",

}

def get_simplified_character(character: str) -> str:
    if len(character) != 1:
        raise TypeError("character should be a string with length 1")
    try:
        return simplify_characters_dict[character]
    except KeyError:
        return character

def simplify_sinhalese_text(text: str) -> str:
    modified_text = ""
    for c in text:
        modified_text += get_simplified_character(c)
    return modified_text

def separate_emojis(text):
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002700-\U000027BF"  # dingbats
        "\U0001F900-\U0001F9FF"  # supplemental symbols
        "\U00002600-\U000026FF"  # miscellaneous
        "\U00002B00-\U00002BFF"  # arrows
        "]+", flags=re.UNICODE
    )
    return emoji_pattern.sub(lambda x: f' {x.group()} ', text)

#-------------------------end:Simplify Sinhala--------------------

def preprocess_text(text: str) -> str:


    # *****to remove Zero Width Joiner (ZWJ)*****
    # text = text.replace("\u200d", "")
    text = separate_emojis(text)


    replacements = load_replacements(REPLACEMENTS_PATH)
    simplify_text=simplify_sinhalese_text(text)

    normalized_text = normalize_romanized_sinhala(simplify_text)

    preprocessed_text = normalize_sinAndRomanSin_text(normalized_text, replacements)

     # Step 6: Tokenize text
    tokens = split_tokens(preprocessed_text)

    # Step 7: Stem words
    stemmed_tokens = [stem_word(token) for token in tokens]

     # Step 8: Join tokens back into a single string
    preprocessed_text = ' '.join(stemmed_tokens)
    preprocessed_text = normalize_sinAndRomanSin_text(preprocessed_text, replacements)


    return preprocessed_text

words_list_path=WORDS_LIST_PATH
words_df=pd.read_csv(words_list_path,usecols=[0],header=None,encoding='utf-8')
words_list=words_df[0].values.tolist()

shaming_words = set([
    "තඩි", "කළු", "කෙටි","කැත","අප්‍රසන්න" ,"අලි","කෙට්ටු","කොට","බතල","කැහැටු","අවලස්සන","විරූපී","අප්පිරිය","මහත","උස","නාකි",
    "tadi","kalui","keti","ketai","apprasanna","ali","kettuyi","kota","batalai","kehetui","avalassanai","virupee","appiriyai","mahatai","usa","naki"

])

body_parts = set([
    "මුහුන", "බඩ", "ඇග", "දත්", "පෙරලු", "උරහිස", "අත", "කකුල්","බෙල්ල" ,"පපුව","පස්ස","ඇගිලි","කට","නහය","කන්"," බුරිය","ඇස","සම",
    "muhuna","muuna","bada","anga","dat","peralu","urahisa","ata","kakula","bella","papuva","passa","kata","nahaya","kan","buriya","esa","sama",

])

positive_words = set([
    "ලස්සන" ,"හැඩ","ප්‍රිය","කඩවසම්","පැහපත්",
    "lassanai","heda","priya","kadavasam","pehepat",

])

animal_insults = set([
    "ඌරා","හරකා","එලදෙන","අලියා","ඇතින්නි","වදුරා",
    "uura","haraka","eladena","aliya","etinna","vadura",

])


non_human_entities = set([
    "ගෙදර","කාර්", "කාර්යාල","වාහන","කාර් එක", "ඉර", "බෝතල","රට","පින්තූර","නිවස","පරිසරය","අහස","ගහ","gaha",
    "gedara","car","karyala","vahana","car eka","ira","botala","rata","pintura","nivasa","parisara","ahasa",
])

def tokenize_fe(text):
    return text.lower().split()

def contains_non_human_target(text):
    words = tokenize_fe(text)
    return any(word in non_human_entities for word in words)

def count_words_in_lexicon(text, lexicon):
    words = tokenize_fe(text)
    return sum(word in lexicon for word in words)

def contains_body_part(text):
    words = tokenize_fe(text)
    return any(word in body_parts for word in words)

def contains_shaming_word(text):
    words = tokenize_fe(text)
    return any(word in shaming_words for word in words)

def contains_positive_word(text):
    words = tokenize_fe(text)
    return any(word in positive_words for word in words)

def contains_sarcasm_emoji(text):
    return any(emoji in text for emoji in sarcasm_emojis)

def contains_animal_insult(text):
    words = tokenize_fe(text)
    return any(word in animal_insults for word in words)


def extract_body_shaming_features(text: str) -> dict:
    features = {}


    features['body_part_present'] = int(contains_body_part(text))
    features['shaming_word_present'] = int(contains_shaming_word(text))
    features['positive_word_present'] = int(contains_positive_word(text))
    features['animal_insult_present'] = int(contains_animal_insult(text))
    features['nonHuman_present'] = int(contains_non_human_target(text))

    features['nonHuman_present_shaming'] = int(features['nonHuman_present'] and features['shaming_word_present'])
    features['body_part_and_shaming'] = int(features['body_part_present'] and features['shaming_word_present'])
    features['body_part_and_postitive'] = int(features['body_part_present'] and features['positive_word_present'])
    features['animal_insult_and_positive'] = int(features['animal_insult_present'] and features['positive_word_present'])

    return features


from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import json
import numpy as np
from tensorflow.keras.metrics import Precision, Recall

# 1. Load model
model = load_model(BODY_SHAMING_MODEL_PATH,
                   custom_objects={'Precision': Precision(), 'Recall': Recall()})

# 2. Load tokenizer
with open(BODY_SHAMING_TOKENIZER_PATH, "rb") as handle:
    tokenizer = pickle.load(handle)

# 3. Load label encoder
with open(BODY_SHAMING_LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)
    

def predict_body_shaming(text_raw):
    # --- Preprocessing ---
    html_cleaned = remove_html_elements(text_raw)
    special_cleaned = remove_special_characters(html_cleaned, words_list)
    preprocessed = preprocess_text(special_cleaned)
    cleaned_text = remove_nonword_entries(preprocessed)


    # --- Tokenize + pad ---
    seq = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(seq, maxlen=50, padding='post')

    # --- Extract features ---
    features = extract_body_shaming_features(cleaned_text)
    feature_values = np.array([list(features.values())], dtype=np.float32)
    print( feature_values)

    # --- Predict ---
    pred_prob = model.predict({
        'text_input': padded,
        'features_input': feature_values
    })[0][0]



    # --- Interpret ---
    threshold = 0.5
    label = "yes" if pred_prob >= threshold else "no"
    return label,pred_prob


@app.route('/detect-body-shaming-text', methods=['POST'])
def detect_body_shaming_text():
    """API endpoint for direct text racism detection"""

    # Check if text is provided in form data
    if 'text' not in request.form:
        return jsonify({
            'success': False,
            'error': 'No text provided in form data',
            'data': None
        }), 400
    
    text = request.form['text']
    
    if not text or not text.strip():
        return jsonify({
            'success': False,
            'error': 'Text cannot be empty',
            'data': None
        }), 400
        
    try:
        # Get racism prediction - returns tuple (label, probability)
        prediction, probability = predict_body_shaming(text)
        
        if prediction is None:
            return jsonify({
                'success': False,
                'error': 'Prediction service unavailable',
                'data': None
            }), 503
        
        # Prepare response with probability included
        response_data = {
            'isBodyShaming': prediction,
            'full_text': text,
            'probability': float(probability),  
        } 
        
        return jsonify(response_data), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'data': None
        }), 500
        
        
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)