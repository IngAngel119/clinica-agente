# Avance de Proyecto 3

Prototipo académico que integra chatbot NLP, clasificador visual ResNet50 y un agente inteligente híbrido mediante una interfaz Streamlit y una API REST Flask.

## Arquitectura

```text
Paciente
   |
Interfaz web (Streamlit)
   |
API REST (Flask)
   |
Agente híbrido
   |---- Regla prioritaria de seguridad/urgencias
   |---- Clasificador textual TF-IDF + Multinomial Naive Bayes
   |---- Base de respuestas administrativas
   |---- Servicio visual ResNet50 (cuando los pesos estén instalados)
   |
Respuesta y registro técnico
```

## Requisitos

Python 3.11 recomendado. Instala dependencias:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Modelos

Los archivos entrenados no se incluyen porque deben generarse a partir de los datos originales autorizados.

- Texto: coloca `dataset_intenciones_clinica.csv` en la raíz y ejecuta `python train_text_model.py`.
- Imágenes: coloca el modelo entrenado como `models/modelo_visual.keras` y las clases, en orden, en `models/clases_visual.json`.

Ejemplo de `clases_visual.json` (solo si coincide con el orden real del entrenamiento):

```json
["glaucoma", "normal"]
```

No uses etiquetas inventadas ni datos clínicos sin autorización. El notebook anterior obtuvo 57.14% de accuracy textual y 50% visual en solo cuatro imágenes de prueba; esos resultados son preliminares y no deben interpretarse como validación clínica.

## Ejecución local

Terminal 1, API:

```bash
python -m api.service
```

Terminal 2, interfaz:

```bash
streamlit run app/streamlit_app.py
```

La API escucha en `http://localhost:5000`; Streamlit suele iniciar en `http://localhost:8501`.

## Endpoints REST

- `GET /health`: estado de la API y disponibilidad de modelos.
- `POST /chat`: JSON `{"message":"¿Qué horarios tienen?"}`.
- `POST /agent`: JSON `{"message":"Perdí la visión de repente"}`.
- `POST /classify-image`: multipart/form-data con campo `image`.

## Despliegue

### API con Cloudflare Tunnel

1. Ejecuta la API en un equipo o servidor que permanezca encendido.
2. Instala `cloudflared` y autentica un túnel nombrado en Cloudflare.
3. Crea una ruta pública HTTPS hacia `http://localhost:5000`.
4. Comprueba `https://TU-DOMINIO/health`.
5. Configura `API_URL` en Streamlit Community Cloud con esa URL HTTPS.

Un túnel rápido es temporal y cambia de URL; para una demostración estable usa un túnel nombrado y un dominio controlado por ti.

### Interfaz con Streamlit Community Cloud

1. Sube este repositorio a GitHub.
2. En Streamlit Community Cloud selecciona el repositorio y el archivo `app/streamlit_app.py`.
3. En App settings → Secrets agrega:

```toml
API_URL = "https://TU-DOMINIO-PUBLICO-DE-CLOUDFLARE"
```

4. Despliega y prueba chat, agente y carga de imagen.

No se puede crear una URL pública desde este paquete: requiere acceso a tu GitHub, cuenta Streamlit, configuración DNS/Cloudflare y un proceso API activo.

## Pruebas

```bash
pytest -q
```

Además de las pruebas automatizadas, registra pruebas manuales de conversación, urgencia, imagen válida, formato no permitido, API desconectada y carga excesiva. Documenta resultados reales, no supuestos.

## Seguridad, ética y límites

- No es un dispositivo médico ni ofrece diagnóstico, pronóstico o tratamiento.
- Una predicción de glaucoma/normal es una etiqueta experimental, no una conclusión clínica.
- La confianza del modelo no equivale a probabilidad clínica calibrada.
- Ante síntomas de alarma, el flujo preventivo recomienda atención médica urgente.
- No envíes datos personales ni imágenes identificables a servicios no autorizados.
- En producción se requieren HTTPS, autenticación, autorización, límites de uso, política de retención, consentimiento y revisión de seguridad.
- Los datos de entrenamiento deben tener procedencia, licencia, etiquetas verificadas y partición por paciente para evitar fuga de datos.

## Monitoreo y mantenibilidad

La API expone `/health`, registra eventos técnicos en `api.log`, limita el tamaño de imágenes y maneja errores HTTP. Los logs no deben almacenar mensajes sensibles ni imágenes. Se recomienda agregar métricas de latencia, tasa de error, volumen de solicitudes y disponibilidad de modelos.

## Mejoras futuras

1. Ampliar y validar el dataset de intenciones.
2. Obtener un conjunto oftalmológico autorizado y representativo.
3. Evaluar por paciente, sensibilidad, especificidad y métricas por clase.
4. Incorporar umbral de abstención y derivación humana.
5. Añadir autenticación y agenda real mediante API segura.
6. Versionar modelos y datasets, y automatizar pruebas y despliegues.
7. Realizar evaluación de usabilidad, sesgo y desempeño con supervisión profesional.
# clinica-agente
