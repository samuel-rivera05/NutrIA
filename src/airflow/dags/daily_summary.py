"""
NutriVision - Daily Nutritional Summary DAG
DAG que genera resúmenes diarios de calorías por usuario
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.amazon.aws.hooks.dynamodb import DynamoDBHook
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
import json
import logging

logger = logging.getLogger(__name__)

# Configuración por defecto del DAG
default_args = {
    'owner': 'nutrivision',
    'depends_on_past': False,
    'start_date': datetime(2026, 1, 1),
    'email': ['admin@nutrivision.com'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 3,
    'retry_delay': timedelta(minutes=5),
}

# Definición del DAG
dag = DAG(
    'daily_nutritional_summary',
    default_args=default_args,
    description='Genera resumen diario de calorías consumidas por usuario',
    schedule_interval='0 0 * * *',  # Diario a medianoche
    catchup=False,
    tags=['nutrivision', 'daily', 'summary'],
)


def extract_daily_data(**context):
    """
    Extrae datos del día anterior desde DynamoDB
    
    Returns:
        Dict con datos diarios por usuario
    """
    execution_date = context['execution_date']
    target_date = execution_date - timedelta(days=1)
    
    logger.info(f"📊 Extrayendo datos del {target_date.strftime('%Y-%m-%d')}")
    
    # Calcular rango de timestamps
    start_of_day = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
    end_of_day = target_date.replace(hour=23, minute=59, second=59, microsecond=999999)
    
    start_ts = int(start_of_day.timestamp())
    end_ts = int(end_of_day.timestamp())
    
    # En producción: usar DynamoDBHook
    # hook = DynamoDBHook(aws_conn_id='aws_default')
    # Para desarrollo local con LocalStack:
    import boto3
    dynamodb = boto3.resource(
        'dynamodb',
        endpoint_url='http://localstack:4566',
        region_name='us-east-1'
    )
    
    table = dynamodb.Table('nutritional_log')
    
    # Scan para obtener todos los items del día
    # En producción: usar Query con GSI por fecha
    response = table.scan(
        FilterExpression='#ts BETWEEN :start AND :end',
        ExpressionAttributeNames={'#ts': 'timestamp'},
        ExpressionAttributeValues={
            ':start': start_ts,
            ':end': end_ts
        }
    )
    
    items = response.get('Items', [])
    
    # Continuar scan si hay más páginas
    while 'LastEvaluatedKey' in response:
        response = table.scan(
            FilterExpression='#ts BETWEEN :start AND :end',
            ExpressionAttributeNames={'#ts': 'timestamp'},
            ExpressionAttributeValues={
                ':start': start_ts,
                ':end': end_ts
            },
            ExclusiveStartKey=response['LastEvaluatedKey']
        )
        items.extend(response.get('Items', []))
    
    logger.info(f"✅ Extraídos {len(items)} registros")
    
    # Guardar en XCom para siguiente task
    context['task_instance'].xcom_push(key='daily_items', value=items)
    
    return len(items)


def aggregate_calories(**context):
    """
    Agrega calorías por usuario
    
    Returns:
        Dict con totales por usuario
    """
    # Recuperar datos de XCom
    items = context['task_instance'].xcom_pull(
        task_ids='extract_daily_data',
        key='daily_items'
    )
    
    if not items:
        logger.warning("⚠️  No hay datos para agregar")
        return {}
    
    logger.info(f"🔢 Agregando calorías de {len(items)} registros")
    
    # Agrupar por usuario
    user_stats = {}
    
    for item in items:
        user_id = item['user_id']
        calories = item['calories']
        label = item['label']
        
        if user_id not in user_stats:
            user_stats[user_id] = {
                'user_id': user_id,
                'total_calories': 0,
                'total_detections': 0,
                'foods': {}
            }
        
        user_stats[user_id]['total_calories'] += calories
        user_stats[user_id]['total_detections'] += 1
        
        # Contar alimentos
        if label not in user_stats[user_id]['foods']:
            user_stats[user_id]['foods'][label] = 0
        user_stats[user_id]['foods'][label] += 1
    
    logger.info(f"✅ Agregados datos de {len(user_stats)} usuarios")
    
    # Guardar en XCom
    context['task_instance'].xcom_push(key='user_stats', value=user_stats)
    
    return len(user_stats)


def generate_report(**context):
    """
    Genera reporte JSON/PDF con los resúmenes
    
    Returns:
        Path del reporte generado
    """
    execution_date = context['execution_date']
    target_date = execution_date - timedelta(days=1)
    date_str = target_date.strftime('%Y-%m-%d')
    
    # Recuperar estadísticas de XCom
    user_stats = context['task_instance'].xcom_pull(
        task_ids='aggregate_calories',
        key='user_stats'
    )
    
    if not user_stats:
        logger.warning("⚠️  No hay estadísticas para generar reporte")
        return None
    
    logger.info(f"📄 Generando reporte para {date_str}")
    
    # Crear reporte
    report = {
        'date': date_str,
        'generated_at': datetime.utcnow().isoformat() + 'Z',
        'total_users': len(user_stats),
        'users': []
    }
    
    for user_id, stats in user_stats.items():
        # Top 5 alimentos
        top_foods = sorted(
            stats['foods'].items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        user_report = {
            'user_id': user_id,
            'total_calories': stats['total_calories'],
            'total_detections': stats['total_detections'],
            'avg_calories_per_detection': round(
                stats['total_calories'] / stats['total_detections'], 2
            ),
            'top_foods': [
                {'food': food, 'count': count}
                for food, count in top_foods
            ]
        }
        
        report['users'].append(user_report)
    
    # Guardar reporte localmente
    report_path = f'/tmp/daily_report_{date_str}.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"✅ Reporte generado: {report_path}")
    
    # Guardar path en XCom
    context['task_instance'].xcom_push(key='report_path', value=report_path)
    
    return report_path


def upload_to_s3(**context):
    """
    Sube el reporte a S3
    
    Returns:
        S3 URI del reporte
    """
    execution_date = context['execution_date']
    target_date = execution_date - timedelta(days=1)
    date_str = target_date.strftime('%Y-%m-%d')
    
    # Recuperar path del reporte
    report_path = context['task_instance'].xcom_pull(
        task_ids='generate_report',
        key='report_path'
    )
    
    if not report_path:
        logger.warning("⚠️  No hay reporte para subir")
        return None
    
    logger.info(f"☁️  Subiendo reporte a S3")
    
    # En producción: usar S3Hook
    # hook = S3Hook(aws_conn_id='aws_default')
    # Para desarrollo local:
    import boto3
    s3_client = boto3.client(
        's3',
        endpoint_url='http://localstack:4566',
        region_name='us-east-1'
    )
    
    bucket = 'nutrivision-data'
    key = f'reports/daily/{date_str}/summary.json'
    
    # Subir archivo
    s3_client.upload_file(
        report_path,
        bucket,
        key
    )
    
    s3_uri = f's3://{bucket}/{key}'
    logger.info(f"✅ Reporte subido: {s3_uri}")
    
    return s3_uri


# Definir tasks
task_extract = PythonOperator(
    task_id='extract_daily_data',
    python_callable=extract_daily_data,
    provide_context=True,
    dag=dag,
)

task_aggregate = PythonOperator(
    task_id='aggregate_calories',
    python_callable=aggregate_calories,
    provide_context=True,
    dag=dag,
)

task_report = PythonOperator(
    task_id='generate_report',
    python_callable=generate_report,
    provide_context=True,
    dag=dag,
)

task_upload = PythonOperator(
    task_id='upload_to_s3',
    python_callable=upload_to_s3,
    provide_context=True,
    dag=dag,
)

# Definir dependencias (orden de ejecución)
task_extract >> task_aggregate >> task_report >> task_upload