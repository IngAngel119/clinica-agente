import os
import requests
import streamlit as st

st.set_page_config(page_title="Clínica de Ojos | Asistente inteligente",
                   page_icon="👁️", layout="wide")
API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "http://127.0.0.1:5000")).rstrip("/")

st.markdown("""
<style>
.main {background-color:#f7fbfd;}
.block-container {padding-top:2rem; max-width:1100px;}
.stButton>button {border-radius:10px; min-height:2.7rem;}
.notice {padding:1rem; border-radius:12px; background:#eaf5f8; color:#17465a;}
</style>
""", unsafe_allow_html=True)

st.title("Asistente inteligente")
st.caption("Clínica de Ojos Monterrey · Prototipo académico")
st.markdown('<div class="notice">Este prototipo ofrece orientación general. No diagnostica, no receta tratamientos y no administra citas reales. Ante una emergencia ocular, busca atención médica urgente.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Estado del sistema")
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        st.write("API:", health.get("status", "desconocido"))
        st.write("Modelo de texto:", "Cargado" if health.get("text_model_loaded") else "No instalado")
        st.write("Modelo visual:", "Cargado" if health.get("vision_model_loaded") else "No instalado")
    except requests.RequestException:
        st.error("No hay conexión con la API.")
    st.caption("No ingreses datos personales ni información clínica identificable.")

tab_chat, tab_image, tab_agent = st.tabs(["Chatbot", "Imagen", "Agente inteligente"])

with tab_chat:
    st.subheader("Consulta información de la clínica")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for item in st.session_state.messages:
        with st.chat_message(item["role"]):
            st.write(item["content"])
    prompt = st.chat_input("Escribe tu pregunta...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        try:
            response = requests.post(f"{API_URL}/chat", json={"message": prompt}, timeout=30)
            data = response.json()
            if response.ok:
                answer = data["response"] + f"\n\n_Intent: {data['intent']} · Confianza: {data['confidence']:.2f}_"
            else:
                answer = data.get("error", "No se pudo procesar la consulta.")
        except requests.RequestException:
            answer = "No fue posible conectar con el servicio. Intenta más tarde."
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

with tab_image:
    st.subheader("Clasificación experimental de imágenes")
    uploaded = st.file_uploader("Carga una imagen ocular (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if uploaded:
        st.image(uploaded, caption="Imagen seleccionada", width=320)
        if st.button("Analizar imagen", key="classify"):
            try:
                response = requests.post(
                    f"{API_URL}/classify-image",
                    files={"image": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=90)
                data = response.json()
                if response.ok:
                    st.success(f"Clase predicha: {data['predicted_class']}")
                    st.metric("Confianza del modelo", f"{data['confidence']:.1%}")
                    st.warning(data["disclaimer"])
                else:
                    st.error(data.get("error", "No fue posible clasificar la imagen."))
            except requests.RequestException:
                st.error("No fue posible conectar con el clasificador visual.")

with tab_agent:
    st.subheader("Coordinación mediante agente híbrido")
    st.write("El agente prioriza reglas de seguridad, utiliza el clasificador de intenciones y selecciona una acción informativa o de derivación.")
    agent_prompt = st.text_input("Escribe una solicitud para el agente", key="agent_input")
    agent_image = st.file_uploader("Imagen opcional para coordinar con ResNet50", type=["png", "jpg", "jpeg"], key="agent_image")
    if st.button("Ejecutar agente") and (agent_prompt.strip() or agent_image is not None):
        try:
            if agent_image is not None:
                response = requests.post(
                    f"{API_URL}/agent",
                    data={"message": agent_prompt},
                    files={"image": (agent_image.name, agent_image.getvalue(), agent_image.type)},
                    timeout=90)
            else:
                response = requests.post(f"{API_URL}/agent", json={"message": agent_prompt}, timeout=30)
            data = response.json()
            if response.ok:
                st.write("**Tipo:**", data["agent_type"])
                st.write("**Acción seleccionada:**", data["action"])
                st.write("**Motivo:**", data["reason"])
                if data.get("chat"):
                    st.write("**Respuesta del chatbot:**", data["chat"]["response"])
                if data.get("image"):
                    if data["image"].get("predicted_class"):
                        st.write("**Clase visual experimental:**", data["image"]["predicted_class"])
                        st.metric("Confianza visual", f"{data['image']['confidence']:.1%}")
                        st.warning(data["image"]["disclaimer"])
                    else:
                        st.info(data["image"].get("message", "El clasificador visual no está disponible."))
                st.json(data)
            else:
                st.error(data.get("error", "No fue posible ejecutar el agente."))
        except requests.RequestException:
            st.error("No fue posible conectar con el agente.")
