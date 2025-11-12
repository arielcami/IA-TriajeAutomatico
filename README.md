# Sistema de Triaje Automatizado - AA3

Sistema de inteligencia artificial para priorización automática de pacientes en entornos médicos, utilizando Machine Learning para predecir niveles de urgencia.

---

## Características Principales

- **Modelo de Machine Learning:** Random Forest Classifier con 98.13% de accuracy  
- **API REST:** FastAPI con documentación automática Swagger  
- **Frontend Moderno:** Interfaz web responsive con validación en tiempo real  
- **Contenerización:** Docker para despliegue consistente  
- **Validación Cruzada:** Stratified K-Fold con RandomizedSearchCV para optimización de hiperparámetros  

---

## Arquitectura del Sistema

```text
proyecto_triaje_aa3/
├── app/main.py              # API FastAPI con soporte CORS
├── static/index.html        # Frontend con Tailwind CSS
├── models/                  # Modelo entrenado y artefactos
├── scripts/train_model.py   # Script de entrenamiento reproducible
├── Dockerfile               # Configuración de contenerización
├── requirements.txt         # Dependencias del proyecto
└── README.md                # Documentación
```

---

## Prerrequisitos

- Python 3.11 (NO SUPERIOR)  
- Docker Desktop (para despliegue contenerizado)

---

## Instalación y Despliegue

### Opción 1: Despliegue con Docker (Recomendada)

```bash
# Construir la imagen Docker
docker build -t sistema-triaje-aa3 .

# Ejecutar el contenedor
docker run -d -p 8000:8000 --name triaje-app sistema-triaje-aa3
```

**Acceder a la aplicación:**

- Frontend: http://localhost:8000  
- Documentación API: http://localhost:8000/api/docs  

---

### Opción 2: Instalación Manual

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar el servidor API
python app/main.py
```

---

## Uso del Sistema

### Interfaz Web

Acceder a `http://localhost:8000` y completar el formulario con los datos del paciente:

- Información demográfica (edad, sexo)
- Signos vitales (temperatura, presión arterial, frecuencia cardíaca, saturación de oxígeno)
- Síntoma principal
- Condiciones médicas relevantes

### Consumo de API REST

Ejemplo de solicitud de predicción:

```bash
curl -X POST "http://localhost:8000/api/predict"   -H "Content-Type: application/json"   -d '{
    "edad": 45,
    "sexo": "M",
    "temperatura": 38.5,
    "presion_sistolica": 140,
    "presion_diastolica": 90,
    "frecuencia_cardiaca": 95,
    "saturacion_oxigeno": 92,
    "sintoma_principal": "dificultad_respirar"
  }'
```

**Respuesta de la API:**

```json
{
  "nivel_urgencia": 2,
  "nivel_urgencia_texto": "Urg. Alta",
  "probabilidades": {
    "clase_0": 0.02,
    "clase_1": 0.08,
    "clase_2": 0.90
  },
  "confidence": 0.90
}
```

---

## Metodología de Machine Learning

**Modelo Seleccionado:** Random Forest Classifier  

### Comparativa con Alternativas

| Modelo | Accuracy | Ventajas | Desventajas |
|--------|-----------|-----------|--------------|
| Random Forest | 98.13% | Robustez, manejo de outliers, importancia de características | Mayor consumo computacional |
| Árbol de Decisión | 97.59% | Alta interpretabilidad, entrenamiento rápido | Propenso a overfitting |
| Regresión Logística | 64.97% | Rapidez, salidas probabilísticas | Relaciones lineales, bajo desempeño |

---

### Procesamiento de Datos

- **Codificación:** Label Encoding para variables categóricas (sexo, síntomas)  
- **Escalado:** No requerido (los árboles son invariantes a escala)  
- **Manejo de valores nulos:** Dataset previamente limpiado  

---

### Estrategia de Validación

- 70% Conjunto de entrenamiento  
- 15% Conjunto de validación (optimización de hiperparámetros)  
- 15% Conjunto de prueba (evaluación final)  

---

### Optimización de Hiperparámetros

```python
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}
```

**Técnica empleada:** RandomizedSearchCV con Validación Cruzada Stratified K-Fold (k=5)

---

### Métricas de Evaluación

**Reporte de Clasificación (Conjunto de Prueba):**

```
              precision    recall  f1-score   support

   Urg. Baja       0.94      0.81      0.87        21
  Urg. Media       0.96      0.98      0.97       124
   Urg. Alta       1.00      1.00      1.00       230

    accuracy                           0.98       375
   macro avg       0.97      0.93      0.95       375
weighted avg       0.98      0.98      0.98       375
```

**Matriz de Confusión:** disponible en `models/confusion_matrix.png`

---

## Endpoints del API

| Método | Endpoint | Descripción |
|--------|-----------|-------------|
| GET | `/` | Interfaz web de la aplicación |
| GET | `/api/health` | Verificación del estado del servicio |
| GET | `/api/sintomas` | Lista de síntomas principales soportados |
| POST | `/api/predict` | Endpoint principal para predicción de urgencia |
| GET | `/api/docs` | Documentación interactiva de la API |

---

## Configuración Docker

**Estructura del Dockerfile:**

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Comandos útiles:**

```bash
# Construcción de imagen
docker build -t sistema-triaje-aa3 .

# Ejecución del contenedor
docker run -d -p 8000:8000 --name triaje-app sistema-triaje-aa3

# Monitoreo de logs
docker logs triaje-app

# Detener contenedor
docker stop triaje-app

# Eliminar contenedor
docker rm triaje-app
```

---

## Análisis de Rendimiento y Limitaciones

### Fortalezas del Modelo

- Alto recall en urgencias altas (99.6%) — crítico para sistemas de triaje  
- Robustez ante valores atípicos — propiedad inherente de Random Forest  
- Interpretabilidad mediante importancia de características  

### Áreas de Mejora

- Recall en urgencia baja (81%) — oportunidad de optimización  
- Dependencia de calidad de datos de entrada  
- Cobertura limitada de historial médico completo  

---

## Consideraciones para Producción

**Recomendaciones de Despliegue:**

- Monitorización continua: métricas de rendimiento y detección de drift de datos  
- Sistema de logging: trazabilidad completa de predicciones  
- Control de versiones: gestión de versiones del modelo y artefactos  
- Pipeline CI/CD: automatización de despliegue y testing  

---

## Información del Desarrollo

**Curso:** Soluciones de Inteligencia Artificial  
**Grupo 1:** Ariel Camilo Peña / Sergio Colan Sanchez / Alexander  
**Evidencia:** AA3 - Sistema Integral de Machine Learning con Docker  

---

## Licencia

Proyecto desarrollado con fines académicos para el curso de **Soluciones de Inteligencia Artificial**.
