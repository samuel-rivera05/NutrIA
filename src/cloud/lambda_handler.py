"""
NutriVision - Lambda Function
Función Lambda para cargar datos de S3 a DynamoDB automáticamente
"""

import json
import boto3
import logging
from datetime import datetime
from typing import Dict
import os

# Configurar logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Clientes AWS (permite override de endpoint para LocalStack/testing)
AWS_ENDPOINT = os.environ.get('AWS_ENDPOINT_URL')

if AWS_ENDPOINT:
    s3_client = boto3.client('s3', endpoint_url=AWS_ENDPOINT)
    dynamodb = boto3.resource('dynamodb', endpoint_url=AWS_ENDPOINT)
else:
    s3_client = boto3.client('s3')
    dynamodb = boto3.resource('dynamodb')

# Variables de entorno
TABLE_NAME = os.environ.get('DYNAMODB_TABLE', 'nutritional_log')
table = dynamodb.Table(TABLE_NAME)


def lambda_handler(event, context):
    """
    Handler principal de Lambda
    
    Trigger: S3 Event (ObjectCreated)
    
    Args:
        event: Evento S3
        context: Contexto de Lambda
        
    Returns:
        Response con status code y mensaje
    """
    # Log del evento (resumen) — evitar imprimir credenciales o datos sensibles
    logger.info(f"📥 Evento recibido: Records={len(event.get('Records', []))}")
    
    try:
        # Procesar cada registro del evento
        processed = 0
        failed = 0
        
        for record in event['Records']:
            try:
                # Extraer información del evento S3
                bucket = record['s3']['bucket']['name']
                key = record['s3']['object']['key']
                
                logger.info(f"🔍 Procesando: s3://{bucket}/{key}")
                
                # Descargar objeto de S3
                response = s3_client.get_object(Bucket=bucket, Key=key)
                content = response['Body'].read().decode('utf-8')
                
                # Parsear JSON Lines (NDJSON)
                items = []
                for line in content.strip().split('\n'):
                    if line:
                        items.append(json.loads(line))
                
                # Insertar en DynamoDB (si hay items válidos)
                if items:
                    valid_items = [it for it in items if validate_item(it)]
                    if valid_items:
                        success = insert_to_dynamodb(valid_items)
                        if success:
                            processed += len(valid_items)
                        else:
                            failed += len(valid_items)
                    else:
                        logger.warning('⚠️  No se encontraron items válidos en el objeto S3')
                        failed += len(items)
                
            except Exception as e:
                logger.error(f"❌ Error procesando registro: {e}")
                failed += 1
        
        # Preparar respuesta
        response = {
            'statusCode': 200 if failed == 0 else 207,
            'body': json.dumps({
                'message': 'Procesamiento completado',
                'processed': processed,
                'failed': failed
            })
        }
        
        logger.info(f"✅ Procesamiento completado: {processed} items procesados, {failed} fallidos")
        return response
        
    except Exception as e:
        logger.error(f"❌ Error en lambda_handler: {e}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'message': 'Error interno',
                'error': str(e)
            })
        }


def insert_to_dynamodb(items: list) -> bool:
    """
    Inserta múltiples items en DynamoDB usando batch_writer
    
    Args:
        items: Lista de items a insertar
        
    Returns:
        True si éxito, False si falla
    """
    try:
        with table.batch_writer() as batch:
            for item in items:
                # Convertir timestamp ISO a Unix timestamp
                ts = datetime.fromisoformat(item['timestamp'].replace('Z', '+00:00'))
                unix_ts = int(ts.timestamp())
                
                # Preparar item para DynamoDB
                db_item = {
                    'user_id': item['user_id'],
                    'timestamp': unix_ts,
                    'food_id': item['food_id'],
                    'label': item['label'],
                    'confidence': item['confidence'],
                    'calories': item['calories_est'],
                    'bbox': json.dumps(item['bbox']),
                    'image_s3_key': item.get('image_url', ''),
                    'processed_at': item.get('processed_at', datetime.utcnow().isoformat())
                }
                
                # Agregar metadata si existe
                if 'metadata' in item:
                    db_item['model_version'] = item['metadata'].get('model_version', 'unknown')
                
                batch.put_item(Item=db_item)
        
        logger.info(f"✅ Insertados {len(items)} items en DynamoDB")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error insertando en DynamoDB: {e}")
        return False


def validate_item(item: Dict) -> bool:
    """
    Valida que un item tiene los campos requeridos
    
    Args:
        item: Item a validar
        
    Returns:
        True si válido, False si no
    """
    required_fields = [
        'food_id', 'user_id', 'timestamp', 'label',
        'confidence', 'bbox', 'calories_est'
    ]
    
    for field in required_fields:
        if field not in item:
            logger.warning(f"⚠️  Item inválido: falta campo '{field}'")
            return False
    
    return True


# Handler para testing local
if __name__ == "__main__":
    # Evento de prueba
    test_event = {
        "Records": [
            {
                "s3": {
                    "bucket": {"name": "nutrivision-data"},
                    "object": {"key": "raw-detections/2026-01-29/batch_1234567890.json"}
                }
            }
        ]
    }
    
    # Ejecutar handler
    response = lambda_handler(test_event, None)
    print(json.dumps(response, indent=2))