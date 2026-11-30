"""Celery application configuration for async document jobs."""

from __future__ import annotations

import os

from celery import Celery

BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
TASK_TIME_LIMIT = int(os.getenv("INDICDOCAI_TASK_TIME_LIMIT", "900"))
TASK_SOFT_TIME_LIMIT = int(os.getenv("INDICDOCAI_TASK_SOFT_TIME_LIMIT", "840"))

celery_app = Celery(
    "indicdocai",
    broker=BROKER_URL,
    backend=RESULT_BACKEND,
    include=["indicdocai.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_time_limit=TASK_TIME_LIMIT,
    task_soft_time_limit=TASK_SOFT_TIME_LIMIT,
)
