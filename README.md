# 🧴 SkinGuard AI

### AI-Powered Skin Disease Detection System

SkinGuard AI is a full-stack web application that uses **Machine Learning (TensorFlow)** to detect skin diseases from uploaded images. It also provides **real-time notifications**, **doctor location support**, and **user interaction features**.

---

## 🚀 Features

* 📸 Upload skin images for disease detection
* 🤖 AI-based prediction using trained TensorFlow model
* 📊 Displays disease name and confidence score
* 📍 Find nearby dermatologists (Google Maps integration)
* 📩 Contact form with MongoDB storage
* 📲 WhatsApp/SMS notifications using Twilio
* 🔐 Authentication service (Node.js microservice)

---

## 🧠 Tech Stack

### Frontend

* HTML, CSS, JavaScript (Custom / Tailwind UI)

### Backend

* Flask (Python)
* TensorFlow (ML model)

### Database

* MongoDB

### Microservices

* Node.js (Contact + Auth services)

### APIs

* Twilio (SMS / WhatsApp)
* Google Maps API

---

## 📁 Project Structure

```bash
Skin_Disease_Detection/
│── app.py
│── model.py
│── model_checkpoint.h5
│── requirements.txt
│── .env
│
├── templates/
├── static/
├── contact-us/      # Node service
├── derma-auth/      # Auth service
```

---

## ⚙️ Installation & Setup

### 🔹 1. Clone Repository

```bash
git clone <your-repo-url>
cd Skin_Disease_Detection
```

---

### 🔹 2. Create Virtual Environment

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

---

### 🔹 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 🔹 4. MongoDB Setup

* Install MongoDB Community Edition
* Start MongoDB service

```bash
net start MongoDB
```

---

### 🔹 5. Environment Variables

Create `.env` file in root folder:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-2.5-flash

MONGO_URI=mongodb://localhost:27017/contactDB

TWILIO_SID=your_twilio_sid
TWILIO_AUTH_TOKEN=your_twilio_auth_token
TWILIO_PHONE_NUMBER=whatsapp:+14155238886
YOUR_PHONE_NUMBER=whatsapp:+91XXXXXXXXXX
```

---

### 🔹 6. Run Application

```bash
python app.py
```

Open in browser:

```
http://localhost:5000
```

---

## 🧪 Available Endpoints

| Endpoint    | Description                   |
| ----------- | ----------------------------- |
| `/`         | Main UI                       |
| `/predict`  | Image upload & prediction API |
| `/send_sms` | Notification service          |
| `/contact`  | Contact form                  |
| `/location` | Find nearby dermatologists    |
| `/test_sms` | Test messaging feature        |

---

## 🔧 Optional Services

### Contact Service

```bash
cd contact-us
npm install
node index.js
```

### Auth Service

```bash
cd derma-auth
npm install
node server.js
```

---

## ⚠️ Important Notes

* MongoDB must be running before starting Flask
* Twilio trial accounts require verified phone numbers
* For India, SMS may be restricted (use WhatsApp instead)
* Ensure `.env` file is correctly configured

---

## 🧠 How It Works

1. User uploads a skin image
2. Flask backend processes the image
3. TensorFlow model predicts the disease
4. Result is displayed with confidence score
5. Notification is sent via Twilio
6. Data can be stored in MongoDB

---

## 💼 Use Cases

* Early skin disease detection
* Telemedicine platforms
* AI healthcare solutions
* Academic ML projects

---

## 🚀 Future Improvements

* Deploy on cloud (Render / AWS / Vercel)
* Improve model accuracy
* Add user dashboard
* Add multi-language support

---

## 👩‍💻 Author

Deepali
Gaganpreet Kaur

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and share it 🚀
