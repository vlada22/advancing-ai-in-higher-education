import pika
import logging
import time  # Add for retry mechanism
from shared_service.config import shared_settings as settings

logger = logging.getLogger(__name__)

class RabbitMQConnection:
    _instance = None

    def __new__(
        cls,
        host: str | None = None,
        port: int | None = None,
        username: str | None = None,
        password: str | None = None,
        virtual_host: str = "/",
    ):
        if not cls._instance:
            cls._instance = super().__new__(cls)

        return cls._instance

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        username: str | None = None,
        password: str | None = None,
        virtual_host: str = "/",
        fail_silently: bool = False,
        **kwargs,
    ):
        self.host = host or settings.rabbitmq_host
        self.port = port or settings.rabbitmq_port
        self.username = username or settings.rabbitmq_user
        self.password = password or settings.rabbitmq_password
        self.virtual_host = virtual_host
        self.fail_silently = fail_silently
        self._connection = None
        self.max_retries = 5  # Set maximum retry attempts for reconnection
        self.retry_delay = 5  # Time to wait between retries

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def connect(self) -> None:
        logger.info(f"Trying to connect to RabbitMQ on host={self.host}, port={self.port}")

        attempt = 0
        while attempt < self.max_retries:
            try:
                credentials = pika.PlainCredentials(self.username, self.password)
                self._connection = pika.BlockingConnection(
                    pika.ConnectionParameters(
                        host=self.host,
                        port=self.port,
                        virtual_host=self.virtual_host,
                        credentials=credentials,
                    )
                )
                logger.info("Connected to RabbitMQ successfully.")
                return
            except pika.exceptions.AMQPConnectionError as e:
                attempt += 1
                logger.warning(f"Failed to connect to RabbitMQ, attempt {attempt}/{self.max_retries}")
                if attempt == self.max_retries:
                    logger.error("Max retries reached. Could not connect to RabbitMQ.")
                    if not self.fail_silently:
                        raise e
                time.sleep(self.retry_delay)  # Wait before retrying

    def publish_message(self, data: str, queue: str):
        channel = self.get_channel()
        channel.queue_declare(
            queue=queue, durable=True, exclusive=False, auto_delete=False
        )
        channel.confirm_delivery()

        try:
            channel.basic_publish(
                exchange="", routing_key=queue, body=data, mandatory=True
            )
            logger.info(
                "Sent message successfully.", queue_type="RabbitMQ", queue_name=queue
            )
        except pika.exceptions.UnroutableError as ep:
            logger.info(
                "Failed to send the message.", queue_type="RabbitMQ", queue_name=queue, error=ep
            )
            raise ep
        except Exception as e:
            logger.error(
                "Failed to send the message.", queue_type="RabbitMQ", queue_name=queue, error=e
            )
            raise e

    def is_connected(self) -> bool:
        return self._connection is not None and self._connection.is_open

    def get_channel(self):
        if self.is_connected():
            return self._connection.channel()
        else:
            logger.warning("Attempted to access a closed connection.")
            self.connect()
            return self._connection.channel()

    def close(self):
        if self.is_connected():
            self._connection.close()
            self._connection = None
            logger.info("Closed RabbitMQ connection.")
