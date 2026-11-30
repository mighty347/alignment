"""
Module: services/dtm_kafka_service.py
Purpose: Kafka Consumer & S3-to-PostgreSQL DEM Ingestion Service.

Listens to 'dtm-ingestion-request' for messages emitted after a DEM file finishes
uploading to S3, downloads the DEM to a local temporary file, ingests and stores
the compressed float32 raster in PostgreSQL (dtm_records + dtm_rasters) keyed by
lsectionId, deletes the local temporary DEM file, and publishes a completion status
event to 'dtm-ingestion-response'.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

try:
    from confluent_kafka import Consumer, KafkaError, Producer
    HAS_KAFKA = True
except ImportError:
    Consumer = None  # type: ignore[assignment, misc]
    Producer = None  # type: ignore[assignment, misc]
    KafkaError = None  # type: ignore[assignment, misc]
    HAS_KAFKA = False

try:
    from alignment.modules.dtm_manager import DTMManager
    from alignment.utils.logger import get_logger
    from alignment.utils.s3_storage import S3StorageManager
except ImportError:
    from modules.dtm_manager import DTMManager
    from utils.logger import get_logger
    from utils.s3_storage import S3StorageManager

logger = get_logger("DtmKafkaService")


class DtmKafkaService:
    """Kafka background service for S3 DEM download and PostgreSQL raster ingestion."""

    _instance: Optional[DtmKafkaService] = None
    _lock = threading.Lock()

    def __init__(
        self,
        dtm_manager: Optional[DTMManager] = None,
        s3_manager: Optional[S3StorageManager] = None,
    ) -> None:
        self.bootstrap_servers = (
            os.getenv("KAFKA_BOOTSTRAP_SERVERS")
            or os.getenv("KAFKA_BROKER")
            or "kafka:14004"
        )
        self.sasl_username = os.getenv("KAFKA_SASL_USERNAME", "admin")
        self.sasl_password = os.getenv("KAFKA_SASL_PASSWORD", "admin-secret")
        self.sasl_mechanism = os.getenv("KAFKA_SASL_MECHANISM", "SCRAM-SHA-256")
        self.security_protocol = os.getenv(
            "KAFKA_SECURITY_PROTOCOL",
            "SASL_PLAINTEXT" if self.sasl_username else "PLAINTEXT",
        )

        self.request_topic = os.getenv("KAFKA_DTM_TOPIC_REQUEST", "dtm-ingestion-request")
        self.response_topic = os.getenv("KAFKA_DTM_TOPIC_RESPONSE", "dtm-ingestion-response")
        self.group_id = os.getenv("KAFKA_DTM_GROUP_ID", "alignment-dtm-service-group")

        self.dtm_manager = dtm_manager or DTMManager()
        self.s3_manager = s3_manager or S3StorageManager()

        self.producer: Optional[Any] = None
        self.consumer: Optional[Any] = None
        self.consumer_thread: Optional[threading.Thread] = None
        self.running = False

        logger.info(
            "Initialized DtmKafkaService: broker=%s, req_topic=%s, res_topic=%s, group=%s",
            self.bootstrap_servers,
            self.request_topic,
            self.response_topic,
            self.group_id,
        )

    @classmethod
    def get_instance(cls) -> DtmKafkaService:
        """Return singleton DtmKafkaService instance."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _get_common_kafka_config(self) -> dict[str, Any]:
        conf: dict[str, Any] = {"bootstrap.servers": self.bootstrap_servers}
        if self.sasl_username and self.sasl_password:
            conf.update({
                "security.protocol": self.security_protocol,
                "sasl.mechanisms": self.sasl_mechanism,
                "sasl.username": self.sasl_username,
                "sasl.password": self.sasl_password,
            })
        return conf

    def start(self) -> None:
        """Start Kafka consumer thread for DEM ingestion requests."""
        if not HAS_KAFKA:
            logger.error("confluent-kafka is not installed. DtmKafkaService cannot start.")
            return
        if self.running:
            logger.info("DtmKafkaService is already running.")
            return

        try:
            self.producer = Producer(self._get_common_kafka_config())
            logger.info("DTM Kafka Producer initialized.")
        except Exception as exc:
            logger.exception("Failed to initialize DTM Kafka Producer: %s", exc)

        self.running = True
        self.consumer_thread = threading.Thread(target=self._run_consumer, daemon=True)
        self.consumer_thread.start()
        logger.info("DTM Kafka Consumer thread started.")

    def stop(self) -> None:
        """Stop Kafka consumer and flush producer."""
        logger.info("Stopping DtmKafkaService...")
        self.running = False
        if self.consumer:
            try:
                self.consumer.close()
            except Exception as exc:
                logger.warning("Error closing DTM Kafka consumer: %s", exc)
        if self.producer:
            try:
                self.producer.flush(timeout=5.0)
            except Exception as exc:
                logger.warning("Error flushing DTM Kafka producer: %s", exc)
        logger.info("DtmKafkaService stopped.")

    def _run_consumer(self) -> None:
        """Consumer polling loop."""
        conf = self._get_common_kafka_config()
        conf.update({
            "group.id": self.group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
        })

        try:
            self.consumer = Consumer(conf)
            self.consumer.subscribe([self.request_topic])
            logger.info("Subscribed to DTM request topic: %s", self.request_topic)
        except Exception as exc:
            logger.exception("Failed to subscribe DTM Kafka Consumer: %s", exc)
            self.running = False
            return

        while self.running:
            try:
                msg = self.consumer.poll(timeout=1.0)
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    logger.error("DTM Kafka consumer error: %s", msg.error())
                    continue

                raw_val = msg.value().decode("utf-8").strip()
                logger.info("Received DEM ingestion request: %s", raw_val)
                try:
                    payload = json.loads(raw_val)
                    self.process_request(payload)
                except Exception as exc:
                    logger.exception("Failed to process DEM Kafka message: %s", exc)
            except Exception as exc:
                if self.running:
                    logger.exception("Unexpected error in DTM Kafka poll loop: %s", exc)

    def _publish_response(self, lsection_id: str, payload: dict[str, Any]) -> None:
        """Publish DEM ingestion completion/failure event to Kafka response topic."""
        if not self.producer:
            logger.warning("DTM Kafka producer not initialized; skipping response publish for %s", lsection_id)
            return
        try:
            self.producer.produce(
                self.response_topic,
                key=lsection_id.encode("utf-8"),
                value=json.dumps(payload).encode("utf-8"),
            )
            self.producer.flush(timeout=5.0)
            logger.info("Published DEM status '%s' for lsectionId=%s", payload.get("status"), lsection_id)
        except Exception as exc:
            logger.exception("Failed to publish DEM response for lsectionId=%s: %s", lsection_id, exc)

    @staticmethod
    def _extract_filename(dem_s3_url: str) -> str:
        """Extract clean filename from S3 URL or path."""
        parsed = urlparse(dem_s3_url)
        candidate = Path(parsed.path or dem_s3_url).name
        return candidate if candidate else "terrain.tif"

    def process_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Download DEM from S3, ingest into PostgreSQL (dtm_records + dtm_rasters),
        delete the local temporary DEM file, and publish completion status.
        """
        target_id = str(
            payload.get("lsectionVersionId")
            or payload.get("versionId")
            or payload.get("lsectionId")
            or payload.get("lsection_id")
            or payload.get("projectId")
            or payload.get("project_id")
            or ""
        ).strip()
        dem_s3_url = str(
            payload.get("demS3Url")
            or payload.get("dem_s3_url")
            or payload.get("s3Url")
            or payload.get("s3_url")
            or payload.get("s3Key")
            or payload.get("s3_key")
            or ""
        ).strip()
        raw_epsg = payload.get("targetEpsg") or payload.get("target_epsg")
        target_epsg = int(raw_epsg) if raw_epsg is not None else None

        if not target_id:
            raise ValueError("DEM ingestion payload missing 'lsectionVersionId' / 'lsectionId' / 'project_id'.")

        job_id = f"dtm_kafka_{uuid.uuid4().hex[:10]}"
        filename = self._extract_filename(dem_s3_url) if dem_s3_url else "terrain.tif"
        temp_file_path: Optional[Path] = None

        try:
            if not dem_s3_url:
                raise ValueError(f"DEM ingestion payload for '{target_id}' missing 'demS3Url'.")
            with tempfile.TemporaryDirectory(prefix="esp_dtm_") as tmp_dir:
                temp_file_path = Path(tmp_dir) / filename
                logger.info("Downloading DEM for id=%s from %s -> %s", target_id, dem_s3_url, temp_file_path)
                self.s3_manager.download_file(dem_s3_url, temp_file_path)

                record = self.dtm_manager.process_dtm_job(
                    job_id=job_id,
                    project_id=target_id,
                    s3_key_or_path=str(temp_file_path),
                    target_epsg=target_epsg,
                )

                if temp_file_path.exists():
                    temp_file_path.unlink(missing_ok=True)
                    logger.info("Deleted local temporary DEM file: %s", temp_file_path)

            response_payload = {
                "type": "DTM_INGESTION_COMPLETED",
                "lsectionVersionId": target_id,
                "versionId": target_id,
                "lsectionId": payload.get("lsectionId") or target_id,
                "projectId": target_id,
                "status": "COMPLETED",
                "dbStatus": record.get("status", "READY"),
                "crsEpsg": record.get("crs_epsg"),
                "minElevationM": record.get("min_elevation_m"),
                "maxElevationM": record.get("max_elevation_m"),
                "sourceFilename": record.get("source_filename", filename),
            }
            self._publish_response(target_id, response_payload)
            return response_payload

        except Exception as exc:
            logger.exception("DEM ingestion failed for id=%s: %s", target_id, exc)
            failure_payload = {
                "type": "DTM_INGESTION_FAILED",
                "lsectionVersionId": target_id,
                "versionId": target_id,
                "lsectionId": payload.get("lsectionId") or target_id,
                "projectId": target_id,
                "status": "FAILED",
                "error": str(exc),
            }
            self._publish_response(target_id, failure_payload)
            raise
        finally:
            if temp_file_path is not None and temp_file_path.exists():
                try:
                    temp_file_path.unlink(missing_ok=True)
                except Exception as cleanup_exc:
                    logger.warning("Could not delete temporary DEM file %s: %s", temp_file_path, cleanup_exc)
