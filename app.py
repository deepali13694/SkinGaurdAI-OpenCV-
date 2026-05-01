import os
import numpy as np
import time
import json
from urllib import request as urllib_request, error as urllib_error
from werkzeug.utils import secure_filename
from flask import Flask, request, jsonify, render_template, redirect, url_for, send_from_directory
from flask_cors import CORS  # Add CORS support
from dotenv import load_dotenv
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import h5py
from flask_pymongo import PyMongo
from twilio.rest import Client  # Twilio WhatsApp Integration

load_dotenv()

app = Flask(__name__, static_folder="static")
CORS(app)  # Enable CORS for all routes

# MongoDB Configuration
app.config["MONGO_URI"] = os.getenv("MONGO_URI", "mongodb://localhost:27017/contactDB")
mongo = PyMongo(app)

# Twilio Configuration
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_NUMBER = "whatsapp:+14155238886"
YOUR_PHONE_NUMBER = os.getenv("YOUR_PHONE_NUMBER", "+918302725007")

client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN) if TWILIO_SID and TWILIO_AUTH_TOKEN else None
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()


def _extract_json_from_text(text):
    """Try to parse a JSON object from a model text response."""
    if not text:
        return None

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    candidate = cleaned[start:end + 1]
    try:
        return json.loads(candidate)
    except Exception:
        return None


def build_default_doctor_advice(disease_details, questionnaire):
    """Create a reliable fallback guidance block for result UI."""
    trigger_hint = questionnaire.get("possible_triggers", "I don't know")
    started_when = questionnaire.get("started_when", "I don't know")

    return {
        "summary": disease_details.get(
            "description",
            "Skin condition detected. Please follow hygiene and monitor symptoms closely."
        ),
        "possible_cause": disease_details.get("cause", "Unknown"),
        "prevention_tips": [
            "Keep the affected area clean and dry.",
            "Avoid scratching or rubbing the skin.",
            "Use mild soap and avoid harsh cosmetic products.",
            "Do not share towels or personal skin items.",
            f"Watch for known trigger patterns: {trigger_hint}."
        ],
        "self_care_tips": [
            disease_details.get("treatment", "Follow prescribed topical care and hydration."),
            f"Track symptom progress since: {started_when}.",
            "Take clear follow-up photos every 2-3 days for monitoring."
        ],
        "what_to_avoid": [
            "Avoid self-prescribing strong steroid creams.",
            "Avoid very hot water over affected skin.",
            "Avoid unknown home remedies that can irritate skin."
        ],
        "when_to_see_doctor": "See a dermatologist urgently if pain, pus, fever, rapid spread, bleeding, or non-healing lesions occur."
    }


def call_gemini_fusion(predicted_disease, confidence, disease_details, questionnaire):
    """Combine model output + symptom questionnaire via Gemini."""
    fallback = build_default_doctor_advice(disease_details, questionnaire)

    if not GEMINI_API_KEY:
        return {
            "status": "not_configured",
            **fallback
        }

    prompt = f"""
You are a dermatology triage assistant. This output is educational only and must avoid definitive diagnosis.

Image model prediction:
- Disease: {predicted_disease}
- Confidence: {confidence:.2f}%

Model reference details:
- Description: {disease_details.get('description', 'N/A')}
- Cause: {disease_details.get('cause', 'N/A')}
- Treatment: {disease_details.get('treatment', 'N/A')}

Patient history questionnaire:
- Started when: {questionnaire.get('started_when', "I don't know")}
- Possible triggers: {questionnaire.get('possible_triggers', "I don't know")}
- Known causes: {questionnaire.get('known_causes', "I don't know")}
- Symptoms in patient's words: {questionnaire.get('symptoms', "I don't know")}

Return ONLY valid JSON with this exact schema:
{{
  "summary": "short merged explanation for user in plain language",
    "possible_cause": "likely cause in simple words",
    "prevention_tips": ["item1", "item2", "item3"],
    "self_care_tips": ["item1", "item2", "item3"],
    "what_to_avoid": ["item1", "item2", "item3"],
    "when_to_see_doctor": "specific warning signs that require doctor visit"
}}
""".strip()

    candidate_models = []
    if GEMINI_MODEL:
        candidate_models.append(GEMINI_MODEL)
    candidate_models.extend([
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash-latest",
        "gemini-1.5-flash"
    ])

    # Preserve order and remove duplicates.
    deduped_models = []
    seen = set()
    for model_name in candidate_models:
        if model_name and model_name not in seen:
            deduped_models.append(model_name)
            seen.add(model_name)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 700
        }
    }

    def ensure_list(value, default_list):
        if isinstance(value, list):
            return [str(item) for item in value if str(item).strip()]
        return default_list

    last_error = None

    for model_name in deduped_models:
        for api_version in ["v1beta", "v1"]:
            endpoint = (
                f"https://generativelanguage.googleapis.com/{api_version}/models/"
                f"{model_name}:generateContent?key={GEMINI_API_KEY}"
            )

            try:
                req = urllib_request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )

                with urllib_request.urlopen(req, timeout=30) as response:
                    response_body = response.read().decode("utf-8")

                model_response = json.loads(response_body)
                candidates = model_response.get("candidates", [])
                if not candidates:
                    raise ValueError("Gemini response has no candidates")

                content = candidates[0].get("content", {})
                parts = content.get("parts", [])
                response_text = "\n".join(
                    part.get("text", "") for part in parts if isinstance(part, dict)
                ).strip()

                parsed = _extract_json_from_text(response_text)
                if not parsed:
                    return {
                        "status": "partial",
                        "model_used": model_name,
                        **fallback,
                        "summary": response_text or fallback["summary"]
                    }

                return {
                    "status": "ok",
                    "model_used": model_name,
                    "summary": parsed.get("summary", fallback["summary"]),
                    "possible_cause": parsed.get("possible_cause", fallback["possible_cause"]),
                    "prevention_tips": ensure_list(parsed.get("prevention_tips"), fallback["prevention_tips"]),
                    "self_care_tips": ensure_list(parsed.get("self_care_tips"), fallback["self_care_tips"]),
                    "what_to_avoid": ensure_list(parsed.get("what_to_avoid"), fallback["what_to_avoid"]),
                    "when_to_see_doctor": parsed.get("when_to_see_doctor", fallback["when_to_see_doctor"])
                }
            except urllib_error.HTTPError as http_error:
                error_text = http_error.read().decode("utf-8", errors="ignore")
                last_error = f"model={model_name}, api={api_version}, code={http_error.code}"

                # Expected during fallback probing; don't spam logs for these.
                if http_error.code in [400, 404]:
                    continue

                print(
                    f"Gemini HTTP error for {model_name} ({api_version}): "
                    f"{http_error.code} - {error_text[:220]}"
                )
                continue
            except Exception as gemini_error:
                last_error = f"model={model_name}, api={api_version}, error={str(gemini_error)}"
                continue

    if last_error:
        print(f"Gemini unavailable, using fallback advice. Last error: {last_error}")

    return {
        "status": "failed",
        "model_used": "none",
        **fallback
    }

def send_sms(disease, to_phone=None, message_body=None):
    """Sends a WhatsApp message using Twilio API."""
    try:
        if not client:
            print("Twilio client is not configured. Check TWILIO_SID and TWILIO_AUTH_TOKEN.")
            return "INVALID_CREDENTIALS"

        if not to_phone:
            to_phone = YOUR_PHONE_NUMBER
        
        # Clean and format phone number
        to_phone = to_phone.replace(" ", "").replace("-", "").replace("(", "").replace(")", "")
        
        # Add country code if not present
        if not to_phone.startswith("+"):
            if to_phone.startswith("91") and len(to_phone) == 12:
                to_phone = "+" + to_phone
            elif len(to_phone) == 10:
                to_phone = "+91" + to_phone
            else:
                to_phone = "+91" + to_phone
        
        to_whatsapp = f"whatsapp:{to_phone}"
        if message_body is None:
            message_body = f"Prediction: {disease}"

        print(f"📤 Sending WhatsApp message to {to_whatsapp}")
        print(f"📝 Message content: {message_body[:100]}...")
        
        message = client.messages.create(
            body=message_body,
            from_=TWILIO_WHATSAPP_NUMBER,
            to=to_whatsapp
        )
        print("WhatsApp message sent:", message.sid)
        return message.sid
    except Exception as e:
        error_msg = str(e)
        print(f"Error sending WhatsApp message: {error_msg}")
        
        # Check for specific Twilio errors
        if "unverified" in error_msg.lower():
            print("🔍 Issue: Phone number not verified. Please verify the number in Twilio Console.")
            return "UNVERIFIED_NUMBER"
        elif "authenticate" in error_msg.lower():
            print("🔍 Issue: Invalid Twilio credentials.")
            return "INVALID_CREDENTIALS"
        else:
            return "SMS_FAILED"

# Create upload directory
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained model with custom options to handle version mismatch
def load_model_safely(model_path):
    """Load model with fallback for version incompatibility"""
    try:
        # Try loading the full model with compile=False
        loaded_model = load_model(model_path, compile=False)
        loaded_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        print("Model loaded successfully with compile=False!")
        return loaded_model
    except Exception as e:
        print(f"Error loading model directly: {e}")
        
        # Fallback: Rebuild the model architecture and load weights
        print("Rebuilding model architecture and loading weights...")
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        base_model.trainable = False
        
        rebuilt_model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(1024, activation='relu'),
            layers.Dense(24, activation='softmax')  # 24 classes based on class_labels
        ])
        
        rebuilt_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        # Try to load weights by layer
        try:
            with h5py.File(model_path, 'r') as f:
                if 'model_weights' in f.keys():
                    rebuilt_model.load_weights(model_path)
                else:
                    # Load weights from the saved model
                    rebuilt_model.load_weights(model_path, by_name=True, skip_mismatch=True)
            print("Model weights loaded successfully!")
            return rebuilt_model
        except Exception as weight_error:
            print(f"Warning: Could not load weights: {weight_error}")
            print("Using model with random weights - predictions may not be accurate!")
            return rebuilt_model

model = load_model_safely("model_checkpoint.h5")

# Disease Labels
class_labels = {
    0: 'Acne', 1: 'Actinic Keratosis', 2: 'Benign Tumors', 3: 'Bullous',
    4: 'Candidiasis', 5: 'Drug Eruption', 6: 'Eczema', 7: 'Hives (Urticaria)',
    8: 'Infestations Bites', 9: 'Lichen', 10: 'Lupus', 11: 'Melanoma',
    12: 'Moles', 13: 'Psoriasis', 14: 'Rosacea', 15: 'Seborrh Keratoses',
    16: 'Skin Cancer', 17: 'Sunlight Damage', 18: 'Tinea',
    19: 'Unknown or No Disease', 20: 'Vascular Tumors', 21: 'Vasculitis',
    22: 'Vitiligo', 23: 'Warts'
}

# Disease Information Dictionary
disease_info = {
    "Acne": {
        "description": "A common skin condition that occurs when hair follicles become clogged with oil and dead skin cells, leading to pimples, blackheads, and whiteheads.",
        "cause": "Hormonal changes, excessive oil production, bacteria, and inflammation.",
        "treatment": "Use topical treatments (benzoyl peroxide, salicylic acid), oral medications, and maintain proper skincare."
    },
    "Actinic Keratosis": {
        "description": "A rough, scaly patch on the skin caused by years of sun exposure, which may develop into skin cancer if untreated.",
        "cause": "Long-term exposure to ultraviolet (UV) light from the sun or tanning beds.",
        "treatment": "Cryotherapy, laser therapy, chemical peels, and topical medications."
    },
    "Benign Tumors": {
        "description": "Non-cancerous growths on or under the skin, usually harmless but sometimes requiring removal.",
        "cause": "Genetic factors, infections, or environmental exposure.",
        "treatment": "Monitoring, surgical removal, or laser therapy if necessary."
    },
    "Bullous": {
        "description": "A skin condition that causes large, fluid-filled blisters, often due to immune system disorders.",
        "cause": "Autoimmune diseases, infections, or allergic reactions.",
        "treatment": "Corticosteroids, immunosuppressants, and proper wound care."
    },
    "Candidiasis": {
        "description": "A fungal infection caused by Candida yeast, often affecting warm, moist areas of the body.",
        "cause": "Weakened immune system, diabetes, prolonged antibiotic use, and poor hygiene.",
        "treatment": "Antifungal creams, oral antifungal medications, and maintaining proper hygiene."
    },
    "Drug Eruption": {
        "description": "An adverse skin reaction caused by medications, leading to rashes, redness, or blisters.",
        "cause": "Allergic reaction or sensitivity to certain drugs.",
        "treatment": "Stopping the medication, antihistamines, corticosteroids, and hydration."
    },
    "Eczema": {
        "description": "A condition that makes the skin red, inflamed, and itchy.",
        "cause": "Genetics, allergens, irritants, and environmental triggers.",
        "treatment": "Moisturizers, corticosteroids, and avoiding known triggers."
    },
    "Hives (Urticaria)": {
        "description": "A skin reaction that causes itchy welts due to an allergic reaction or unknown triggers.",
        "cause": "Allergens, stress, infections, or medications.",
        "treatment": "Antihistamines, corticosteroids, and avoiding allergens."
    },
    "Infestations Bites": {
        "description": "Skin irritation and rashes caused by insect bites or parasitic infections such as scabies or lice.",
        "cause": "Bites from mosquitoes, fleas, ticks, mites, or lice infestations.",
        "treatment": "Topical creams, antihistamines, and proper hygiene to prevent further infestations."
    },
    "Lichen": {
        "description": "A skin condition characterized by thick, scaly patches that may be itchy or painful.",
        "cause": "Autoimmune reactions, chronic inflammation, or unknown triggers.",
        "treatment": "Corticosteroid creams, antihistamines, and phototherapy."
    },
    "Lupus": {
        "description": "An autoimmune disease that affects the skin, causing rashes and sensitivity to sunlight.",
        "cause": "Genetic predisposition, environmental factors, and immune system dysfunction.",
        "treatment": "Anti-inflammatory drugs, immunosuppressants, and avoiding sunlight exposure."
    },
    "Melanoma": {
        "description": "A serious and aggressive form of skin cancer that develops from melanocytes.",
        "cause": "Excessive UV exposure, genetic mutations, and fair skin type.",
        "treatment": "Surgical removal, chemotherapy, immunotherapy, and radiation therapy."
    },
    "Moles": {
        "description": "Clusters of pigmented skin cells that appear as small, dark brown spots.",
        "cause": "Genetic factors, sun exposure, and hormonal changes.",
        "treatment": "Usually harmless, but removal is recommended if a mole changes in size, shape, or color."
    },
    "Psoriasis": {
        "description": "A chronic autoimmune skin disease that speeds up the life cycle of skin cells, causing scaly patches.",
        "cause": "Immune system dysfunction, genetic factors, and environmental triggers.",
        "treatment": "Topical treatments, phototherapy, and systemic medications."
    },
    "Rosacea": {
        "description": "A chronic skin condition causing redness, visible blood vessels, and bumps on the face.",
        "cause": "Unknown, but triggers include sun exposure, stress, spicy foods, and alcohol.",
        "treatment": "Topical treatments, antibiotics, laser therapy, and avoiding triggers."
    },
    "Seborrh Keratoses": {
        "description": "Non-cancerous, wart-like growths that appear on the skin, often with age.",
        "cause": "Genetics and aging.",
        "treatment": "Cryotherapy, laser removal, or electrosurgery if necessary."
    },
    "Skin Cancer": {
        "description": "Uncontrolled growth of abnormal skin cells, often due to sun exposure.",
        "cause": "UV radiation, genetics, and weakened immune system.",
        "treatment": "Surgery, chemotherapy, radiation therapy, and immunotherapy."
    },
    "Sunlight Damage": {
        "description": "Skin damage caused by prolonged exposure to UV rays, leading to premature aging and increased cancer risk.",
        "cause": "Excessive sun exposure, tanning beds, and lack of sunscreen use.",
        "treatment": "Sunscreen, antioxidants, retinoids, and skin-repairing treatments."
    },
    "Tinea": {
        "description": "A fungal infection affecting the skin, scalp, or nails, also known as ringworm.",
        "cause": "Fungal overgrowth due to moisture, poor hygiene, or direct contact.",
        "treatment": "Antifungal creams, oral antifungal medications, and maintaining dry skin."
    },
    "Unknown or No Disease": {
        "description": "No recognizable skin disease detected.",
        "cause": "N/A",
        "treatment": "Consult a dermatologist if symptoms persist."
    },
    "Vascular Tumors": {
        "description": "Abnormal growth of blood vessels in the skin, which may be benign or malignant.",
        "cause": "Genetic mutations, environmental triggers, or unknown causes.",
        "treatment": "Monitoring, laser therapy, or surgical removal if necessary."
    },
    "Vasculitis": {
        "description": "Inflammation of blood vessels, leading to skin rashes, ulcers, or organ damage.",
        "cause": "Autoimmune conditions, infections, or allergic reactions.",
        "treatment": "Corticosteroids, immunosuppressants, and managing underlying conditions."
    },
    "Vitiligo": {
        "description": "A condition where the skin loses its pigment cells, causing white patches.",
        "cause": "Autoimmune disorder, genetic factors, and unknown triggers.",
        "treatment": "Topical corticosteroids, light therapy, and skin grafting."
    },
    "Warts": {
        "description": "Small, rough skin growths caused by the human papillomavirus (HPV).",
        "cause": "Direct contact with HPV, weakened immune system.",
        "treatment": "Cryotherapy, salicylic acid, and laser removal."
    }
}

# Function to preprocess image
def preprocess_image(img_path):
    """Preprocess image for model prediction"""
    try:
        print(f"🖼️ Loading image from: {img_path}")
        # Verify file exists
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image file not found: {img_path}")
        
        # Load and preprocess image
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        print(f"✅ Image preprocessed successfully. Shape: {img_array.shape}")
        return img_array
        
    except Exception as e:
        print(f"❌ Error preprocessing image: {str(e)}")
        raise Exception(f"Failed to preprocess image: {str(e)}")

# Home route
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# Route to serve uploaded images
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# Contact page route
@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "GET":
        return send_from_directory("contact-us", "public/index.html")
    
    elif request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        message = request.form.get("message")

        if not name or not email or not message:
            return jsonify({"error": "All fields are required"}), 400

        # Insert into MongoDB
        mongo.db.contacts.insert_one({"name": name, "email": email, "message": message})

        return jsonify({"message": "Message sent successfully!"}), 201

# Fetch messages from MongoDB
@app.route("/messages", methods=["GET"])
def get_messages():
    contacts = list(mongo.db.contacts.find({}, {"_id": 0}))
    return jsonify(contacts), 200

# Location page route
@app.route("/location", methods=["GET"])
def location():
    return render_template("location.html")

# SMS route
@app.route("/send_sms", methods=["POST"])
def send_sms_route():
    """Send SMS with disease prediction results"""
    print("🚨 SMS route called!")
    print(f"📥 Request data: {request.json}")
    try:
        data = request.json
        if not data:
            print("❌ No JSON data received")
            return jsonify({"status": "error", "message": "No data received"}), 400
            
        phone = data.get('phone')
        disease = data.get('disease')
        description = data.get('description', '')
        treatment = data.get('treatment', '')
        
        print(f"📞 Phone: {phone}")
        print(f"🦠 Disease: {disease}")
        print(f"📝 Description: {description[:50]}...")
        print(f"💊 Treatment: {treatment[:50]}...")
        
        # Validate phone number
        if not phone or len(phone) < 10:
            return jsonify({"status": "error", "message": "Valid phone number is required"})
        
        print(f"📱 Attempting to send SMS to: {phone}")
        print(f"🦠 Disease: {disease}")
        print(f"📝 Description length: {len(description)}")
        print(f"💊 Treatment length: {len(treatment)}")
        
        # Create message (without emojis for Twilio compatibility)
        message_body = f"""DermaSense.ai Skin Analysis Report

Disease Detected: {disease}

Description: {description[:150]}{'...' if len(description) > 150 else ''}

Treatment: {treatment[:150]}{'...' if len(treatment) > 150 else ''}

WARNING: This is an AI prediction. Please consult a dermatologist for accurate diagnosis.

Stay healthy!"""
        
        print(f"📤 Message to send: {message_body[:100]}...")
        
        # Send WhatsApp message
        sms_sid = send_sms(disease=disease, to_phone=phone, message_body=message_body)

        if sms_sid == "UNVERIFIED_NUMBER":
            return jsonify({"status": "error", "message": "Phone number not verified. Please verify it in Twilio Console or try a different number."})
        elif sms_sid == "INVALID_CREDENTIALS":
            return jsonify({"status": "error", "message": "Invalid Twilio credentials. Please check your Account SID and Auth Token."})
        elif sms_sid and sms_sid not in ["SMS_FAILED", "UNVERIFIED_NUMBER", "INVALID_CREDENTIALS"]:
            print(f"✅ WhatsApp message sent successfully! SID: {sms_sid}")
            return jsonify({"status": "success", "message": "WhatsApp message sent successfully", "sid": sms_sid})
        else:
            return jsonify({"status": "error", "message": "Failed to send WhatsApp message - Unknown error"})
            
    except Exception as e:
        print(f"❌ SMS sending error: {str(e)}")
        return jsonify({"status": "error", "message": str(e)})

# Debug route to test if Flask is working
@app.route("/debug", methods=["GET"])
def debug():
    return jsonify({"status": "Flask server is working!", "routes": ["/", "/send_sms", "/test_sms", "/debug"]})

# Test SMS route
@app.route("/test_sms", methods=["GET", "POST"])
def test_sms():
    """Test SMS functionality"""
    try:
        if request.method == "GET":
            return """
            <!DOCTYPE html>
            <html>
            <head><title>Test SMS - DermaSense.ai</title></head>
            <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px;">
                <h2>🧪 Test SMS Functionality</h2>
                <p><strong>Note:</strong> This is a Twilio Trial Account. SMS can only be sent to verified phone numbers.</p>
                <form method="POST">
                    <input type="tel" name="phone" placeholder="Enter phone number (+919876543210)" required style="padding: 10px; width: 300px; margin: 10px 0;">
                    <br>
                    <button type="submit" style="padding: 10px 20px; background: #007bff; color: white; border: none; cursor: pointer;">Test SMS</button>
                </form>
                <hr>
                <h3>📋 Instructions:</h3>
                <ol>
                    <li>Visit <a href="https://console.twilio.com/us1/develop/phone-numbers/manage/verified" target="_blank">Twilio Console - Verified Numbers</a></li>
                    <li>Click "Add a new number"</li>
                    <li>Enter and verify your phone number</li>
                    <li>Then test SMS here</li>
                </ol>
            </body>
            </html>
            """
        
        phone = request.form.get('phone')
        if not phone:
            return "Phone number required"
        
        message = "🧪 Test WhatsApp from DermaSense.ai - Twilio is working! Your phone number can now receive disease analysis reports."
        sms_sid = send_sms(disease="Test Message", to_phone=phone, message_body=message)
        
        if sms_sid == "UNVERIFIED_NUMBER":
            return f"""
            <!DOCTYPE html>
            <html>
            <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px;">
                <h2>⚠️ Phone Number Not Verified</h2>
                <p><strong>Phone Number:</strong> {phone}</p>
                <p>This number is not verified with Twilio. Trial accounts can only send SMS to verified numbers.</p>
                <h3>To verify your number:</h3>
                <ol>
                    <li><a href="https://console.twilio.com/us1/develop/phone-numbers/manage/verified" target="_blank">Go to Twilio Console</a></li>
                    <li>Click "Add a new number"</li>
                    <li>Enter: <strong>{phone}</strong></li>
                    <li>Complete the verification process</li>
                    <li>Come back and test again</li>
                </ol>
                <a href="/test_sms" style="color: #007bff;">← Back to Test</a>
            </body>
            </html>
            """
        elif sms_sid and sms_sid not in ["SMS_FAILED", "INVALID_CREDENTIALS"]:
            return f"""
            <!DOCTYPE html>
            <html>
            <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px;">
                <h2>✅ SMS Sent Successfully!</h2>
                <p><strong>Phone Number:</strong> {phone}</p>
                <p><strong>Message SID:</strong> {sms_sid}</p>
                <p>Check your phone for the test message. This number can now receive disease analysis reports from DermaSense.ai!</p>
                <a href="/test_sms" style="color: #007bff;">← Test Another Number</a>
            </body>
            </html>
            """
        else:
            return f"""
            <!DOCTYPE html>
            <html>
            <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px;">
                <h2>❌ SMS Failed</h2>
                <p><strong>Phone Number:</strong> {phone}</p>
                <p>Failed to send SMS. Please check Twilio credentials or try again.</p>
                <a href="/test_sms" style="color: #007bff;">← Try Again</a>
            </body>
            </html>
            """
            
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Predict route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        print("🔍 Prediction request received")
        if "file" not in request.files:
            print("❌ No file in request")
            return jsonify({"error": "No file uploaded!"}), 400
        
        file = request.files["file"]
        print(f"📁 File received: {file.filename}")
        if file.filename == "":
            print("❌ Empty filename")
            return jsonify({"error": "No selected file!"}), 400
        
        # Validate file type
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            return jsonify({"error": "Invalid file type. Please upload an image."}), 400
        
        # Create secure filename with timestamp
        filename = secure_filename(file.filename)
        timestamp = str(int(time.time()))
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        
        # Ensure upload directory exists
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
        
        # Save the file
        file.save(filepath)
        print(f"💾 File saved to: {filepath}")
        
        # Verify file was saved correctly
        if not os.path.exists(filepath):
            return jsonify({"error": "Failed to save uploaded file"}), 500

        # Preprocess and predict
        print("🔄 Starting prediction...")
        img_array = preprocess_image(filepath)
        predictions = model.predict(img_array)
        class_index = np.argmax(predictions)
        confidence = float(np.max(predictions)) * 100

        # Symptom questionnaire values from the frontend popup
        questionnaire = {
            "started_when": request.form.get("started_when", "I don't know").strip() or "I don't know",
            "possible_triggers": request.form.get("possible_triggers", "I don't know").strip() or "I don't know",
            "known_causes": request.form.get("known_causes", "I don't know").strip() or "I don't know",
            "symptoms": request.form.get("symptoms", "I don't know").strip() or "I don't know"
        }

        # Get Disease Name
        predicted_disease = class_labels[class_index]
        print(f"✅ Prediction complete: {predicted_disease} ({confidence:.2f}%)")

        # Get Disease Details (if available)
        disease_details = disease_info.get(predicted_disease, {
            "description": "No information available.",
            "cause": "Unknown.",
            "treatment": "Consult a doctor for further evaluation."
        })
        gemini_fusion = call_gemini_fusion(
            predicted_disease,
            confidence,
            disease_details,
            questionnaire
        )

        # Create URL for the uploaded image
        image_url = f"/uploads/{filename}"

        result = {
            "disease": predicted_disease,
            "confidence": confidence,
            "description": disease_details["description"],
            "cause": disease_details["cause"],
            "treatment": disease_details["treatment"],
            "image_path": image_url,
            "questionnaire": questionnaire,
            "doctor_advice": gemini_fusion
        }

        return jsonify(result)  # Return JSON response
        
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
