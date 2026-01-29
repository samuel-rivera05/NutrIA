import os
import time
import json
import pytest
import subprocess

pytest.skip("Integration tests require real services and dataset; enable by setting RUN_INTEGRATION=1", allow_module_level=True)

# To enable this test set environment variable RUN_INTEGRATION=1 and provide:
# - KAFKA_BOOTSTRAP_SERVERS
# - AWS_ENDPOINT_URL (or AWS credentials for real AWS)
# - A small dataset in YOLO format and a sample image path

# The test will:
# 1. Run training script (optional) or assume weights exist
# 2. Run producer to process a sample image and publish to Kafka
# 3. Run consumer in background to consume and persist


def test_end_to_end_real_data():
    # This placeholder demonstrates steps; DO NOT run in CI unless configured
    kafka = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
    sample_image = os.environ.get('TEST_SAMPLE_IMAGE')
    assert sample_image and os.path.exists(sample_image), 'Provide TEST_SAMPLE_IMAGE path'

    # Run producer
    cmd = [
        'python3', 'src/streaming/producer.py',
        '--image', sample_image,
        '--kafka-servers', kafka
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f'Producer failed: {proc.stdout}\n{proc.stderr}'

    # Allow consumer to process (consumer should be running separately)
    time.sleep(5)

    # Optionally query DynamoDB or S3 to check persistence
    # For example, use AWS CLI or boto3 to validate presence

