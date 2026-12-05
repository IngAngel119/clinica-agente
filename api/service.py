import os, re, logging
from pathlib import Path
from logging.handlers import RotatingFileHandler

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

import unicodedata
import nltk

from nltk.tokenize import wordpunct_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

nltk.download("stopwords", quiet=True)

STOPWORDS_ES = set(stopwords.words("spanish"))
STEMMER = SnowballStemmer("spanish")


def normalizar(texto):
    texto = str(texto).lower().strip()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(
        c for c in texto
        if unicodedata.category(c) != "Mn"
    )
    texto = re.sub(r"[^a-zñ\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def preprocesar(texto):
    tokens = wordpunct_tokenize(normalizar(texto))
    tokens = [
        t for t in tokens
        if t not in STOPWORDS_ES and len(t) > 1
    ]
    return [STEMMER.stem(t) for t in tokens]


def tokenizador_para_tfidf(texto):
    return preprocesar(texto)

BASE = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE / "models"))
TEXT_MODEL_PATH = MODEL_DIR / "modelo_texto.joblib"
VISION_MODEL_PATH = MODEL_DIR / "modelo_visual.keras"
VISION_CLASSES_PATH = MODEL_DIR / "clases_visual.json"
MAX_IMAGE_MB = int(os.getenv("MAX_IMAGE_MB", "8"))
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_MB * 1024 * 1024
CORS(app)

logger = logging.getLogger("clinic_api")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler(BASE / "api.log", maxBytes=500_000, backupCount=3)
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
if not logger.handlers:
    logger.addHandler(handler)

_text_model = None
_vision_model = None
_vision_classes = None

URGENT_TERMS = [
    "perdi la vision", "perdida subita", "no veo de repente",
    "dolor ocular intenso", "quimico", "golpe fuerte en el ojo",
    "perdida repentina de vision"
]

RESPONSES = {
    "saludo": "Hola. Soy el asistente virtual de la Clínica de Ojos Monterrey. ¿Cómo puedo orientarte?",
    "despedida": "Gracias por comunicarte. Que tengas buen día.",
    "servicios": "Puedo compartir información general sobre los servicios oftalmológicos de ejemplo. Confirma los servicios vigentes con la clínica.",
    "horarios": "El horario de ejemplo del prototipo es de lunes a viernes de 8:00 a 17:00. Verifica el horario directamente con la clínica.",
    "ubicacion": "La dirección de ejemplo registrada en el prototipo es Av. Chepevera 777, Monterrey. Confirma la dirección antes de acudir.",
    "solicitar_cita": "Puedo orientarte para solicitar una cita, pero este prototipo no reserva horarios reales. Contacta al personal administrativo.",
    "requisitos": "Como referencia del prototipo, considera llevar identificación y estudios previos si los tienes. Confirma los requisitos con la clínica.",
    "modificar_cita": "Para modificar una cita real debes comunicarte con el personal administrativo.",
    "cancelar_cita": "Este prototipo no cancela citas reales; contacta al personal administrativo.",
    "urgencia": "Si presentas pérdida súbita de visión, dolor intenso o una lesión química, busca atención médica urgente. Este asistente no realiza diagnósticos.",
    "ayuda": "Puedo orientar sobre servicios, horarios, ubicación, requisitos y solicitudes de cita.",
    "confirmacion": "Entendido. Para acciones sobre citas reales se requiere confirmación del personal.",
    "desconocida": "No identifiqué la solicitud. Puedes preguntar por servicios, horarios, ubicación o citas."
}

def normalize(text):
    import unicodedata
    text = str(text).lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-zñ\s]", " ", text)).strip()

def load_models():
    global _text_model, _vision_model, _vision_classes
    if TEXT_MODEL_PATH.exists() and _text_model is None:
        import joblib
        _text_model = joblib.load(TEXT_MODEL_PATH)
        logger.info("Modelo textual cargado")
    if VISION_MODEL_PATH.exists() and _vision_model is None:
        import tensorflow as tf
        _vision_model = tf.keras.models.load_model(VISION_MODEL_PATH)
        _vision_classes = json_load_classes()
        logger.info("Modelo visual cargado")

def json_load_classes():
    import json
    if VISION_CLASSES_PATH.exists():
        return json.loads(VISION_CLASSES_PATH.read_text(encoding="utf-8"))
    return []

def urgent_override(message):
    msg = normalize(message)
    return any(term in msg for term in URGENT_TERMS)

def predict_intent(message):
    if urgent_override(message):
        return "urgencia", 1.0, "regla_seguridad"
    load_models()
    if _text_model is None:
        return "desconocida", 0.0, "modelo_no_instalado"
    probabilities = _text_model.predict_proba([message])[0]
    idx = int(np.argmax(probabilities))
    return str(_text_model.classes_[idx]), float(probabilities[idx]), "tfidf_naive_bayes"

def chat_result(message):
    intent, confidence, source = predict_intent(message)
    return {
        "intent": intent,
        "confidence": round(confidence, 4),
        "source": source,
        "response": RESPONSES.get(intent, RESPONSES["desconocida"]),
        "model_ready": _text_model is not None or source == "regla_seguridad"
    }

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(file_storage):
    load_models()
    if _vision_model is None:
        raise RuntimeError("El modelo visual no está instalado. Agrega models/modelo_visual.keras y models/clases_visual.json.")
    from PIL import Image
    import tensorflow as tf
    image = Image.open(file_storage.stream).convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype=np.float32)
    arr = tf.keras.applications.resnet50.preprocess_input(np.expand_dims(arr, axis=0))
    probs = _vision_model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))
    classes = _vision_classes or [f"clase_{i}" for i in range(len(probs))]
    return {"predicted_class": classes[idx], "confidence": round(float(probs[idx]), 4),
            "disclaimer": "Resultado experimental; no constituye diagnóstico médico."}

@app.get("/health")
def health():
    try:
        load_models()
        return jsonify({"status": "ok", "service": "clinic-ai-api",
                        "text_model_loaded": _text_model is not None,
                        "vision_model_loaded": _vision_model is not None}), 200
    except Exception as exc:
        logger.exception("Error al revisar salud")
        return jsonify({"status": "degraded", "error": str(exc)}), 200

@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    if not message:
        return jsonify({"error": "El campo message es obligatorio."}), 400
    try:
        result = chat_result(message)
        logger.info("chat intent=%s source=%s", result["intent"], result["source"])
        return jsonify(result)
    except Exception:
        logger.exception("Fallo en /chat")
        return jsonify({"error": "No fue posible procesar el mensaje."}), 500

@app.post("/classify-image")
def classify_image():
    if "image" not in request.files:
        return jsonify({"error": "Adjunta una imagen en el campo image."}), 400
    image = request.files["image"]
    if not image.filename or not allowed_file(image.filename):
        return jsonify({"error": "Formato no permitido. Usa PNG, JPG o JPEG."}), 400
    try:
        result = predict_image(image)
        logger.info("image class=%s", result["predicted_class"])
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.exception("Fallo en /classify-image")
        return jsonify({"error": "No fue posible analizar la imagen."}), 500

@app.post("/agent")
def agent():
    # Acepta JSON para consultas de texto o multipart/form-data para texto + imagen.
    if request.content_type and request.content_type.startswith("multipart/form-data"):
        message = str(request.form.get("message", "")).strip()
        image = request.files.get("image")
    else:
        data = request.get_json(silent=True) or {}
        message = str(data.get("message", "")).strip()
        image = None
    if not message and image is None:
        return jsonify({"error": "Proporciona un mensaje, una imagen o ambos."}), 400
    try:
        chat_data = chat_result(message) if message else None
        image_data = None
        if image is not None:
            if not image.filename or not allowed_file(image.filename):
                return jsonify({"error": "Formato de imagen no permitido. Usa PNG, JPG o JPEG."}), 400
            try:
                image_data = predict_image(image)
            except RuntimeError as exc:
                image_data = {"status": "unavailable", "message": str(exc)}

        # Agente híbrido: regla preventiva + clasificación textual + selección de herramienta visual.
        if chat_data and chat_data["intent"] == "urgencia":
            action = "derivar_atencion_urgente"
            explanation = "La regla preventiva tiene prioridad sobre la clasificación estadística."
        elif image_data and image_data.get("predicted_class"):
            action = "presentar_resultado_visual_experimental"
            explanation = "Se ejecutó el clasificador visual; la salida no es un diagnóstico."
        elif chat_data and chat_data["intent"] == "desconocida":
            action = "solicitar_aclaracion_o_personal"
            explanation = "La intención no pudo identificarse con suficiente información."
        elif chat_data and chat_data["intent"] in {"solicitar_cita", "modificar_cita", "cancelar_cita"}:
            action = "orientar_y_derivar_a_administracion"
            explanation = "Las operaciones de agenda son simuladas y requieren intervención administrativa."
        else:
            action = "consultar_base_de_respuestas"
            explanation = "Se seleccionó una respuesta informativa según la intención detectada."
        logger.info("agent action=%s intent=%s image=%s",
                    action, chat_data["intent"] if chat_data else "none", image_data is not None)
        return jsonify({"agent_type": "hibrido", "action": action,
                        "reason": explanation, "chat": chat_data, "image": image_data,
                        "medical_safety": "No diagnostica ni sustituye al profesional."})
    except Exception:
        logger.exception("Fallo en /agent")
        return jsonify({"error": "El agente no pudo coordinar la solicitud."}), 500

@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"La imagen supera el límite de {MAX_IMAGE_MB} MB."}), 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
