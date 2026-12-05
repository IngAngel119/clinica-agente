# Documentación técnica y memoria del proyecto

## 1. Problema
La gestión manual de preguntas frecuentes y solicitudes de citas puede saturar los canales de atención, generar demoras y provocar errores administrativos. El prototipo orienta a pacientes y apoya al personal, sin reemplazarlo.

## 2. Objetivo
Integrar un asistente virtual que identifique intenciones, responda preguntas frecuentes, coordine servicios de inferencia y permita una clasificación experimental de imágenes oftalmológicas.

## 3. Usuarios
- Pacientes que consultan servicios, horarios, ubicación, requisitos o citas.
- Personal administrativo que atiende solicitudes.
- Administradores que mantienen información y supervisan el sistema.

## 4. Alcance y restricciones
Incluye saludo, despedida, servicios, horarios, ubicación, requisitos, solicitudes simuladas de cita, confirmación, ayuda, mensajes desconocidos y detección preventiva de posibles urgencias. No consulta agenda real, no modifica expedientes y no diagnostica.

## 5. Componentes recuperados
- NLP: normalización, tokenización NLTK, stopwords y SnowballStemmer español.
- Clasificador de texto: TF-IDF con unigramas/bigramas y Multinomial Naive Bayes.
- Clasificador visual: ResNet50 preentrenada, entrada 224x224, Global Average Pooling, Dropout y Softmax.
- Resultados previos: 57.14% accuracy textual en prueba de 49 mensajes; 50% accuracy, precision, recall y F1 ponderado en 4 imágenes de prueba (2 por clase).
- Primer avance: 100% de cumplimiento de los casos automatizados reportados, con incidencia manual inicial en ubicación.

## 6. Agente inteligente
Se selecciona una arquitectura híbrida:
1. Reactiva: regla prioritaria de seguridad para síntomas de alarma.
2. Deliberativa ligera: identifica intención y decide la herramienta/acción apropiada.
3. Coordinación: devuelve respuesta informativa, aclaración o derivación administrativa. La clasificación visual se invoca por su endpoint específico desde la interfaz.

## 7. Flujo integrado
Usuario → Streamlit → Flask → agente → (reglas de seguridad / clasificador de intención / respuestas / clasificador visual) → respuesta a Streamlit. Las operaciones de agenda permanecen simuladas.

## 8. Implicaciones éticas
Privacidad y minimización de datos; consentimiento y procedencia lícita de imágenes; sesgo por edad, sexo, origen, equipo o población; explicabilidad limitada de ResNet50; riesgo de falsa tranquilidad o alarma; supervisión humana; accesibilidad; transparencia sobre limitaciones; seguridad de API y registros. No se presenta el sistema como herramienta diagnóstica.

## 9. Desempeño, escalabilidad y mantenibilidad
El prototipo permite separar interfaz y servicios. Para escalar se recomienda ejecutar API detrás de servidor WSGI, limitar concurrencia y tamaño de archivos, añadir colas para inferencia pesada, cachear modelos en memoria, medir latencia y errores, versionar artefactos y automatizar pruebas. TensorFlow puede elevar consumo de memoria y tiempo de arranque en plataformas gratuitas.

## 10. Pruebas y evidencias
Los tests automatizados incluidos cubren health, validación de entrada y prioridad de urgencia. La ejecución debe documentarse con fecha, entorno, versión, resultado esperado, resultado observado y evidencia. No declarar despliegue ni pruebas manuales hasta ejecutarlos.

## 11. Demostración
Guion sugerido: (1) abrir URL pública; (2) consultar horarios; (3) solicitar una cita simulada; (4) probar frase de urgencia y observar derivación; (5) cargar una imagen autorizada con el modelo visual instalado; (6) mostrar el estado de salud de la API; (7) explicar límites y resultados.

## 12. Mejoras futuras
Dataset mayor y validado, evaluación externa, abstención por baja confianza, autenticación, agenda real, transferencia humana, monitoreo, auditoría de sesgo, accesibilidad y CI/CD.
