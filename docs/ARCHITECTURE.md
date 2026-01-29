# NutriVision - Arquitectura Técnica

Este documento resume la arquitectura, diseño de almacenamiento, políticas IAM y pasos para levantar el entorno local.

## Resumen

NutriVision es una arquitectura Cloud-Vision que incluye:
- Ingesta: YOLO detector → Kafka (topic: `food_detections_raw`)
- Procesamiento: Consumer procesa mensajes y persiste en S3 y DynamoDB
- Almacenamiento: S3 para imágenes y artefactos, DynamoDB para historial nutricional
- Orquestación: Airflow para tareas periódicas (resúmenes diarios, limpieza, evaluación)
- API: FastAPI para detecciones y consultas
- Observabilidad: CloudWatch para logs y métricas

## S3 - Estructura de buckets

Bucket principal: `nutrivision-data`

Estructura recomendada:
```
nutrivision-data/
├── images-raw/YYYY-MM-DD/       # Imágenes originales (ingesta)
├── images-processed/YYYY-MM-DD/ # Imágenes con bounding boxes
├── raw-detections/YYYY-MM-DD/   # NDJSON con detecciones brutas
├── reports/daily/YYYY-MM-DD/    # Resúmenes diarios
└── models/                      # Checkpoints y artefactos de entrenamiento
```

Lifecycle (ejemplo):
- `images-raw/`: Transición a Glacier tras 90 días, eliminación a los 365 días.
- `images-processed/`: Eliminar tras 180 días.
- `raw-detections/`: Retener 30 días.

## DynamoDB - Tabla `nutritional_log`

Esquema propuesto:
- PK: `user_id` (String)
- SK: `timestamp` (Number, Unix epoch)
- Atributos: `food_id`, `label`, `confidence`, `calories`, `image_s3_key`, `processed_at`, `model_version`

Índices secundarios sugeridos:
- GSI `food_id-index`: PartitionKey=`food_id` (consultas por alimento)
- GSI `user_date-index`: PartitionKey=`user_id`, SortKey=`timestamp` (rango por fecha)

Capacidad y escalado:
- Recomendar `PAY_PER_REQUEST` (On-Demand) durante desarrollo y pruebas.
- En producción, habilitar auto-scaling y monitorear `ConsumedReadCapacityUnits`/`ConsumedWriteCapacityUnits`.

## Lambda: `s3_to_dynamodb_loader`

- Trigger: S3 ObjectCreated (para `raw-detections/`)
- Permisos mínimos: `s3:GetObject`, `dynamodb:PutItem`, `logs:PutLogEvents` (ver templates en `infrastructure/iam`).
- Timeout: 60s (ajustable)

## Seguridad - IAM

No incluir credenciales en el repo. Usar roles (IAM) y/o LocalStack para pruebas locales.

Plantillas de políticas se encuentran en `infrastructure/iam/`.

## Observabilidad

- Logs: Envío a CloudWatch (Lambda, API, Airflow)
- Métricas: `MessagesProcessed`, `BatchesProcessed`, `InferenceTimeMs`, `APIRequestLatency`.
- Alarmas: errores de Lambda > N, DynamoDB throttles > M, Kafka lag > L.

## Levantar entorno local (resumen)

1. Instalar dependencias:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Levantar servicios con Docker Compose:

```bash
docker compose -f infrastructure/docker-compose.yaml up --build
```

3. Crear topics (el servicio `kafka-init` crea `food_detections_raw` automáticamente en el compose).

4. Ejecutar API (local):

```bash
cd src/api
uvicorn main:app --host 0.0.0.0 --port 8000
```

5. Ejecutar producer/consumer de ejemplo:

```bash
python src/streaming/producer.py --image tests/data/sample.jpg
python src/streaming/consumer.py --kafka-servers localhost:9092
```

## Notas de seguridad

- NO subir credenciales AWS al repositorio. Para pruebas locales con LocalStack, exportar:

```bash
export AWS_ENDPOINT_URL=http://localhost:4566
export AWS_ACCESS_KEY_ID=test
export AWS_SECRET_ACCESS_KEY=test
export AWS_REGION=us-east-1
```

En producción, asignar roles IAM a los recursos (EC2/ECS/Lambda) y usar Secrets Manager para credenciales si es necesario.
