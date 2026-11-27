"""Celery worker application and async document processing tasks."""

from indicdocai.workers.celery_app import celery_app
from indicdocai.workers.tasks import process_document_task

__all__ = ["celery_app", "process_document_task"]
