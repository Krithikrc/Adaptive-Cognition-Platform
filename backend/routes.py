"""
API Routes for task management
"""
import os
import uuid
import json
from flask import Blueprint, request, jsonify
try:
    from rq import Queue
except ImportError:
    Queue = None
from datetime import datetime
import redis

api_bp = Blueprint('rq_api', __name__)

# Redis connection
REDIS_URL = os.getenv('REDIS_URL')
if REDIS_URL and REDIS_URL.startswith(('redis://', 'rediss://')):
    if REDIS_URL.startswith('rediss://'):
        redis_client = redis.from_url(REDIS_URL, decode_responses=False, ssl_cert_reqs=None)
    else:
        redis_client = redis.from_url(REDIS_URL, decode_responses=False)
else:
    redis_client = redis.Redis(
        host=os.getenv('REDIS_HOST', 'localhost'),
        port=int(os.getenv('REDIS_PORT', 6379)),
        db=int(os.getenv('REDIS_DB', 0)),
        decode_responses=False,
        socket_connect_timeout=1
    )

import threading
_local_jobs = {}

def is_redis_available():
    try:
        redis_client.ping()
        return True
    except BaseException:
        return False

def run_local_job(task_id, data):
    try:
        from worker.tasks import generate_learning_path_for_worker
        res = generate_learning_path_for_worker(data)
        _local_jobs[task_id]['status'] = 'finished'
        _local_jobs[task_id]['result'] = res
    except Exception as e:
        _local_jobs[task_id]['status'] = 'failed'
        _local_jobs[task_id]['error'] = str(e)

@api_bp.route('/generate', methods=['POST'])
def generate_path():
    try:
        data = request.get_json()
        required_fields = ['topic', 'expertise_level', 'duration_weeks', 'time_commitment']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        if is_redis_available():
            q = Queue('learning-paths', connection=redis_client)
            job = q.enqueue('worker.tasks.generate_learning_path_for_worker', data)
            task_id = job.id
        else:
            task_id = str(uuid.uuid4())
            _local_jobs[task_id] = {'status': 'queued', 'result': None, 'error': None}
            # Start background thread
            t = threading.Thread(target=run_local_job, args=(task_id, data))
            t.start()

        return jsonify({
            "task_id": task_id,
            "status": "queued",
            "message": "Learning path generation started"
        }), 202
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/status/<task_id>', methods=['GET'])
def get_status(task_id):
    try:
        if task_id in _local_jobs:
            job = _local_jobs[task_id]
            resp = {"task_id": task_id, "status": job['status']}
            if job['status'] == 'finished':
                resp['result'] = job['result']
            elif job['status'] == 'failed':
                resp['error'] = job['error']
            return jsonify(resp), 200

        q = Queue('learning-paths', connection=redis_client)
        job = q.fetch_job(task_id)
        if job is None:
            return jsonify({"error": "Task not found"}), 404
        
        resp = {
            "task_id": job.id,
            "status": job.get_status()
        }
        if job.is_finished:
            resp["result"] = job.result
        if job.is_failed:
            resp["error"] = str(job.exc_info)
        return jsonify(resp), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/result/<task_id>', methods=['GET'])
def get_result(task_id):
    try:
        if task_id in _local_jobs:
            job = _local_jobs[task_id]
            if job['status'] != 'finished':
                return jsonify({"error": "Task not yet complete", "status": job['status']}), 202
            return jsonify(job['result']), 200

        q = Queue('learning-paths', connection=redis_client)
        job = q.fetch_job(task_id)
        if job is None:
            return jsonify({"error": "Task not found"}), 404
        
        if not job.is_finished:
            return jsonify({
                "error": "Task not yet complete",
                "status": job.get_status()
            }), 202
        
        return jsonify(job.result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500
