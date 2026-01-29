"""
NutriVision - FastAPI Application
API REST para interactuar con el sistema
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import boto3
from datetime import datetime, timedelta
import logging
import uuid
import sys
from pathlib import Path
import os
from kafka import KafkaProducer

# Importar detector
sys.path.append(str(Path(__file__).parent.parent))
from models.yolo_detector import FoodDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================================
# INICIALIZACIÓN DE LA APP
# ==========================================

app = FastAPI(
    title="NutriVision API",
    description="API para detección de alimentos y estimación calórica",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción: especificar dominios
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Clientes AWS
dynamodb = boto3.resource('dynamodb', endpoint_url='http://localhost:4566')  # LocalStack
s3_client = boto3.client('s3', endpoint_url='http://localhost:4566')

# Detector YOLO
detector = FoodDetector(model_path="yolov8n.pt")
# Kafka bootstrap servers (env or default)
KAFKA_SERVERS = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
_kafka_producer = None

def get_kafka_producer():
    global _kafka_producer
    if _kafka_producer is None:
        servers = KAFKA_SERVERS.split(',')
        _kafka_producer = KafkaProducer(
            bootstrap_servers=servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
    return _kafka_producer

# ==========================================
# MODELOS PYDANTIC
# ==========================================

class DetectionResponse(BaseModel):
    label: str
    confidence: float
    bbox: List[int]
    calories: int

class DetectResponse(BaseModel):
    status: str
    food_id: str
    user_id: str
    timestamp: str
    detections: List[DetectionResponse]
    total_calories: int
    processing_time_ms: float

class HistoryItem(BaseModel):
    food_id: str
    timestamp: int
    label: str
    confidence: float
    calories: int
    image_s3_key: str

class HistoryResponse(BaseModel):
    user_id: str
    count: int
    total_calories: int
    items: List[HistoryItem]

class StatsResponse(BaseModel):
    user_id: str
    period: str
    total_detections: int
    total_calories: int
    avg_calories_per_day: float
    top_foods: List[dict]

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str
    services: dict

# ==========================================
# UTILIDADES
# ==========================================

def verify_token(authorization: Optional[str] = Header(None)):
    """Verificar token de autorización (simplificado)"""
    if not authorization:
        raise HTTPException(status_code=401, detail="Token requerido")
    
    # En producción: verificar JWT token
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Token inválido")
    
    return authorization.replace("Bearer ", "")

# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/", tags=["General"])
async def root():
    """Endpoint raíz"""
    return {
        "message": "🍎 NutriVision API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/api/v1/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    Health check endpoint
    
    Verifica el estado de todos los servicios
    """
    services_status = {
        "api": "healthy",
        "yolo_detector": "healthy" if detector.model else "unhealthy",
        "dynamodb": "unknown",
        "s3": "unknown"
    }
    
    # Verificar DynamoDB
    try:
        table = dynamodb.Table('nutritional_log')
        table.table_status
        services_status["dynamodb"] = "healthy"
    except:
        services_status["dynamodb"] = "unhealthy"
    
    # Verificar S3
    try:
        s3_client.list_buckets()
        services_status["s3"] = "healthy"
    except:
        services_status["s3"] = "unhealthy"
    
    # Status general
    all_healthy = all(v == "healthy" for v in services_status.values())
    
    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        timestamp=datetime.utcnow().isoformat() + 'Z',
        version="1.0.0",
        services=services_status
    )

@app.post("/api/v1/detect", response_model=DetectResponse, tags=["Detection"])
async def detect_food(
    file: UploadFile = File(...),
    user_id: str = "default_user",
    token: str = Depends(verify_token)
):
    """
    Detecta alimentos en una imagen
    
    **Parámetros:**
    - **file**: Imagen a analizar (JPEG, PNG)
    - **user_id**: ID del usuario (opcional)
    
    **Returns:**
    - Detecciones con bounding boxes y calorías estimadas
    """
    import time
    start_time = time.time()
    
    try:
        # Validar tipo de archivo
        if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
            raise HTTPException(
                status_code=400,
                detail="Formato no soportado. Usa JPEG o PNG"
            )
        
        # Guardar imagen temporalmente
        temp_path = f"/tmp/{uuid.uuid4()}.jpg"
        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Ejecutar detección
        logger.info(f"🔍 Detectando alimentos para user_id={user_id}")
        detections = detector.detect(temp_path, visualize=False)
        
        if not detections:
            return DetectResponse(
                status="no_detections",
                food_id=str(uuid.uuid4()),
                user_id=user_id,
                timestamp=datetime.utcnow().isoformat() + 'Z',
                detections=[],
                total_calories=0,
                processing_time_ms=round((time.time() - start_time) * 1000, 2)
            )
        
        # Formatear respuesta
        detection_responses = [
            DetectionResponse(
                label=d['label'],
                confidence=d['confidence'],
                bbox=d['bbox'],
                calories=d['calories_est']
            )
            for d in detections
        ]
        
        total_calories = sum(d.calories for d in detection_responses)
        food_id = str(uuid.uuid4())
        
        # Opcionalmente: guardar en S3 y DynamoDB aquí
        # O enviar a Kafka para procesamiento asíncrono
        
        processing_time = round((time.time() - start_time) * 1000, 2)
        
        logger.info(
            f"✅ Detección completada: {len(detections)} alimentos, "
            f"{total_calories} kcal, {processing_time}ms"
        )
        
        # Publicar detecciones a Kafka y opcionalmente subir imagen a S3
        try:
            # Subir imagen a S3 si está disponible (LocalStack or AWS)
            s3_uploaded_url = None
            try:
                aws_endpoint = os.environ.get('AWS_ENDPOINT_URL')
                if aws_endpoint or os.environ.get('AWS_ACCESS_KEY_ID'):
                    s3 = boto3.client('s3', endpoint_url=aws_endpoint) if aws_endpoint else boto3.client('s3')
                    bucket = 'nutrivision-data'
                    key = f"images-raw/{datetime.utcnow().date()}/{Path(temp_path).name}"
                    with open(temp_path, 'rb') as fh:
                        s3.put_object(Bucket=bucket, Key=key, Body=fh)
                    s3_uploaded_url = f"s3://{bucket}/{key}"
            except Exception as e:
                logger.debug(f"⚠️  No se pudo subir imagen a S3: {e}")

            # Enviar cada detección a Kafka
            kp = get_kafka_producer()
            for d in detection_responses:
                msg = {
                    'food_id': str(uuid.uuid4()),
                    'user_id': user_id,
                    'timestamp': datetime.utcnow().isoformat() + 'Z',
                    'label': d.label,
                    'confidence': d.confidence,
                    'bbox': d.bbox,
                    'calories_est': d.calories,
                    'image_url': s3_uploaded_url or ''
                }
                try:
                    kp.send('food_detections_raw', value=msg)
                except Exception as e:
                    logger.warning(f"❌ No se pudo enviar mensaje a Kafka: {e}")
            try:
                kp.flush(timeout=5)
            except Exception:
                pass
        except Exception:
            logger.debug('⚠️  Pipeline async (S3/Kafka) falló, continuando')

        return DetectResponse(
            status="success",
            food_id=food_id,
            user_id=user_id,
            timestamp=datetime.utcnow().isoformat() + 'Z',
            detections=detection_responses,
            total_calories=total_calories,
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"❌ Error en detección: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/history/{user_id}", response_model=HistoryResponse, tags=["History"])
async def get_history(
    user_id: str,
    days: int = 7,
    limit: int = 100,
    token: str = Depends(verify_token)
):
    """
    Obtiene historial nutricional de un usuario
    
    **Parámetros:**
    - **user_id**: ID del usuario
    - **days**: Número de días hacia atrás (default: 7)
    - **limit**: Máximo de items a retornar (default: 100)
    """
    try:
        table = dynamodb.Table('nutritional_log')
        
        # Calcular rango de timestamps
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(days=days)
        
        start_ts = int(start_time.timestamp())
        end_ts = int(end_time.timestamp())
        
        # Query DynamoDB
        response = table.query(
            KeyConditionExpression='user_id = :uid AND #ts BETWEEN :start AND :end',
            ExpressionAttributeNames={'#ts': 'timestamp'},
            ExpressionAttributeValues={
                ':uid': user_id,
                ':start': start_ts,
                ':end': end_ts
            },
            Limit=limit,
            ScanIndexForward=False  # Orden descendente (más recientes primero)
        )
        
        items = response.get('Items', [])
        
        # Formatear items
        history_items = [
            HistoryItem(
                food_id=item['food_id'],
                timestamp=item['timestamp'],
                label=item['label'],
                confidence=item['confidence'],
                calories=item['calories'],
                image_s3_key=item.get('image_s3_key', '')
            )
            for item in items
        ]
        
        total_calories = sum(item.calories for item in history_items)
        
        logger.info(f"📊 Historial recuperado: {len(history_items)} items para {user_id}")
        
        return HistoryResponse(
            user_id=user_id,
            count=len(history_items),
            total_calories=total_calories,
            items=history_items
        )
        
    except Exception as e:
        logger.error(f"❌ Error obteniendo historial: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/stats/{user_id}", response_model=StatsResponse, tags=["Statistics"])
async def get_stats(
    user_id: str,
    period: str = "week",  # week, month, year
    token: str = Depends(verify_token)
):
    """
    Obtiene estadísticas agregadas de un usuario
    
    **Parámetros:**
    - **user_id**: ID del usuario
    - **period**: Periodo de análisis (week, month, year)
    """
    try:
        # Mapear periodo a días
        period_days = {
            "week": 7,
            "month": 30,
            "year": 365
        }
        
        if period not in period_days:
            raise HTTPException(status_code=400, detail="Periodo inválido")
        
        days = period_days[period]
        
        # Obtener historial
        table = dynamodb.Table('nutritional_log')
        
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(days=days)
        
        start_ts = int(start_time.timestamp())
        end_ts = int(end_time.timestamp())
        
        response = table.query(
            KeyConditionExpression='user_id = :uid AND #ts BETWEEN :start AND :end',
            ExpressionAttributeNames={'#ts': 'timestamp'},
            ExpressionAttributeValues={
                ':uid': user_id,
                ':start': start_ts,
                ':end': end_ts
            }
        )
        
        items = response.get('Items', [])
        
        if not items:
            return StatsResponse(
                user_id=user_id,
                period=period,
                total_detections=0,
                total_calories=0,
                avg_calories_per_day=0,
                top_foods=[]
            )
        
        # Calcular estadísticas
        total_detections = len(items)
        total_calories = sum(item['calories'] for item in items)
        avg_calories = total_calories / days
        
        # Top alimentos
        food_counts = {}
        for item in items:
            label = item['label']
            food_counts[label] = food_counts.get(label, 0) + 1
        
        top_foods = [
            {"food": food, "count": count}
            for food, count in sorted(food_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        ]
        
        logger.info(f"📈 Estadísticas calculadas para {user_id} ({period})")
        
        return StatsResponse(
            user_id=user_id,
            period=period,
            total_detections=total_detections,
            total_calories=total_calories,
            avg_calories_per_day=round(avg_calories, 2),
            top_foods=top_foods
        )
        
    except Exception as e:
        logger.error(f"❌ Error calculando estadísticas: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ==========================================
# STARTUP Y SHUTDOWN
# ==========================================

@app.on_event("startup")
async def startup_event():
    """Evento de inicio"""
    logger.info("🚀 NutriVision API iniciada")
    logger.info("📡 Detector YOLO cargado")

@app.on_event("shutdown")
async def shutdown_event():
    """Evento de cierre"""
    logger.info("🛑 NutriVision API detenida")

# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )