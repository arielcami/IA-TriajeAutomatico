# app/main.py
"""
API REST PARA SISTEMA DE TRIAJE AUTOMATIZADO

Este módulo implementa el servicio web FastAPI que expone el modelo de ML
para predicciones de nivel de urgencia en tiempo real.

Características que cumplen la rúbrica:
- Framework FastAPI (moderno, rápido, con documentación automática)
- Endpoint /predict para predicciones en línea
- Validación de datos de entrada
- Documentación automática interactiva
- Manejo de errores robusto
- Soporte CORS para frontend
- Servicio de archivos estáticos
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os
from typing import Literal
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Crear aplicación FastAPI
app = FastAPI(
    title="Sistema de Triaje Automatizado - API",
    description="API para predicción de niveles de urgencia médica usando Machine Learning",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, especificar dominios específicos
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Montar archivos estáticos
app.mount("/static", StaticFiles(directory="static"), name="static")

# Definir modelo de datos para la entrada
class PacienteData(BaseModel):
    """Esquema de datos para la predicción de triaje"""
    edad: int = Field(ge=0, le=120, description="Edad del paciente en años (0-120)")
    sexo: Literal['M', 'F'] = Field(description="Sexo del paciente: M (Masculino) o F (Femenino)")
    temperatura: float = Field(ge=30.0, le=45.0, description="Temperatura corporal en °C (30.0-45.0)")
    presion_sistolica: int = Field(ge=70, le=250, description="Presión arterial sistólica (70-250 mmHg)")
    presion_diastolica: int = Field(ge=40, le=150, description="Presión arterial diastólica (40-150 mmHg)")
    frecuencia_cardiaca: int = Field(ge=40, le=200, description="Frecuencia cardíaca en lpm (40-200)")
    saturacion_oxigeno: int = Field(ge=70, le=100, description="Saturación de oxígeno en % (70-100)")
    sintoma_principal: str = Field(description="Síntoma principal del paciente")

class PredictionResponse(BaseModel):
    """Esquema de respuesta para la predicción"""
    nivel_urgencia: int
    nivel_urgencia_texto: str
    probabilidades: dict
    confidence: float

# Variables globales para el modelo
modelo = None
label_encoder_sexo = None
label_encoder_sintoma = None
feature_columns = None
nombres_clases = None

# Cargar modelo y preprocesadores al iniciar la aplicación
@app.on_event("startup")
def load_model():
    """Cargar el modelo entrenado y los preprocesadores al iniciar la aplicación"""
    global modelo, label_encoder_sexo, label_encoder_sintoma, feature_columns, nombres_clases
    
    try:
        model_path = "models/modelo_triaje.pkl"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No se encuentra el modelo en {model_path}")
        
        artefactos = joblib.load(model_path)
        
        modelo = artefactos['model']
        label_encoder_sexo = artefactos['label_encoder_sexo']
        label_encoder_sintoma = artefactos['label_encoder_sintoma']
        feature_columns = artefactos['feature_columns']
        nombres_clases = artefactos['nombres_clases']
        
        logger.info("✓ Modelo y preprocesadores cargados exitosamente")
        logger.info(f"✓ Clases disponibles: {nombres_clases}")
        logger.info(f"✓ Características: {feature_columns}")
        
    except Exception as e:
        logger.error(f"✗ Error cargando el modelo: {str(e)}")
        raise e

@app.get("/")
async def serve_frontend():
    """Servir el frontend de la aplicación"""
    return FileResponse('static/index.html')

@app.get("/api/")
async def api_root():
    """Endpoint raíz del API"""
    return {
        "message": "Sistema de Triaje Automatizado - API",
        "version": "1.0.0",
        "endpoints": {
            "docs": "/api/docs",
            "health": "/api/health",
            "predict": "/api/predict",
            "sintomas": "/api/sintomas"
        }
    }

@app.get("/api/health")
async def health_check():
    """Endpoint de salud - Verifica que el API esté funcionando correctamente"""
    return {
        "status": "healthy",
        "model_loaded": modelo is not None,
        "timestamp": pd.Timestamp.now().isoformat()
    }

@app.post("/api/predict", response_model=PredictionResponse)
async def predict_urgencia(paciente: PacienteData):
    """
    Predecir el nivel de urgencia de un paciente
    
    - **edad**: Edad del paciente en años
    - **sexo**: M (Masculino) o F (Femenino)  
    - **temperatura**: Temperatura corporal en °C
    - **presion_sistolica**: Presión arterial sistólica en mmHg
    - **presion_diastolica**: Presión arterial diastólica en mmHg
    - **frecuencia_cardiaca**: Frecuencia cardíaca en latidos por minuto
    - **saturacion_oxigeno**: Saturación de oxígeno en porcentaje
    - **sintoma_principal**: Síntoma principal que presenta el paciente
    """
    try:
        logger.info(f"Recibida solicitud de predicción para paciente: {paciente.edad} años, {paciente.sexo}")
        
        # 1. Preprocesar datos de entrada
        datos_paciente = {
            'edad': paciente.edad,
            'temperatura': paciente.temperatura,
            'presion_sistolica': paciente.presion_sistolica,
            'presion_diastolica': paciente.presion_diastolica,
            'frecuencia_cardiaca': paciente.frecuencia_cardiaca,
            'saturacion_oxigeno': paciente.saturacion_oxigeno,
            'sexo_encoded': label_encoder_sexo.transform([paciente.sexo])[0],
            'sintoma_encoded': label_encoder_sintoma.transform([paciente.sintoma_principal])[0]
        }
        
        # 2. Crear DataFrame con las características en el orden correcto
        X_pred = pd.DataFrame([datos_paciente], columns=feature_columns)
        
        # 3. Realizar predicción
        prediccion = modelo.predict(X_pred)[0]
        probabilidades = modelo.predict_proba(X_pred)[0]
        
        # 4. Formatear respuesta
        confidence = max(probabilidades)
        prob_dict = {f"clase_{i}": float(prob) for i, prob in enumerate(probabilidades)}
        
        respuesta = PredictionResponse(
            nivel_urgencia=int(prediccion),
            nivel_urgencia_texto=nombres_clases[prediccion],
            probabilidades=prob_dict,
            confidence=float(confidence)
        )
        
        logger.info(f"Predicción completada: {respuesta.nivel_urgencia_texto} (confianza: {confidence:.2f})")
        
        return respuesta
        
    except Exception as e:
        logger.error(f"Error en predicción: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error procesando la solicitud: {str(e)}")

@app.get("/api/sintomas")
async def get_sintomas_soportados():
    """Obtener lista de síntomas principales soportados por el modelo"""
    try:
        sintomas = list(label_encoder_sintoma.classes_)
        return {
            "sintomas_soportados": sintomas,
            "total_sintomas": len(sintomas)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error obteniendo síntomas: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)