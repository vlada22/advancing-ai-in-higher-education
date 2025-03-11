import json
import time
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Optional, Set
import logging
from bytewax.inputs import FixedPartitionedSource, StatefulSourcePartition
from shared_service.config import shared_settings as settings
from shared_service.rabbitmq_client import RabbitMQConnection
from ingestion_service.models.md_message import MdMessage  # Assuming PdfMessage is defined elsewhere
from pydantic import ValidationError
import threading
from pika.exceptions import ChannelClosedByBroker, StreamLostError

logger = logging.getLogger(__name__)

class RabbitMQPartition(StatefulSourcePartition[MdMessage, Set[str]]):
    """
    A partition that reads messages from a RabbitMQ queue using basic_consume, ensuring non-blocking behavior.
    Manages the state of unacknowledged messages and periodically polls RabbitMQ for new messages.
    """

    def __init__(self, queue_name: str, resume_state: Optional[Set[str]] = None) -> None:
        self._in_flight_msg_ids = resume_state or set()
        self.queue_name = queue_name
        self.connection = RabbitMQConnection()
        self._messages = []  # Store incoming messages here
        self._consume_thread = None  # Thread to handle message consumption
        self._stop_event = threading.Event()  # Event to stop the thread

        logger.info(f"Connected to RabbitMQ queue: {self.queue_name}")

        # Start consuming messages in a separate thread
        self._start_consuming()

    def _start_consuming(self):
        """
        Start consuming messages from RabbitMQ asynchronously using basic_consume.
        """
        attempt = 0
        max_retries = 5  # Define maximum retry attempts
        retry_delay = 5  # Time to wait between retries

        while attempt < max_retries:
            try:
                self.connection.connect()
                self.channel = self.connection.get_channel()

                # Declare the queue if it doesn't exist
                self.channel.queue_declare(queue=self.queue_name, durable=True)

                def callback(ch, method, properties, body):
                    try:
                        # Parse and validate the message
                        message_data = MdMessage.model_validate_json(body)
                        self._in_flight_msg_ids.add(method.delivery_tag)
                        self._messages.append(message_data)
                        logger.info(f"Received and validated message: {method.delivery_tag}")

                        # Acknowledge the message
                        ch.basic_ack(delivery_tag=method.delivery_tag)
                        self._in_flight_msg_ids.remove(method.delivery_tag)
                        logger.info(f"Acknowledged message: {method.delivery_tag}")

                    except ValidationError as e:
                        logger.error(f"Validation error: {e}")
                        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

                self.channel.basic_consume(queue=self.queue_name, on_message_callback=callback, auto_ack=False)

                # Start a thread to process the messages
                self._consume_thread = threading.Thread(target=self.channel.start_consuming)
                self._consume_thread.start()
                return  # Exit the retry loop if successful

            except (ChannelClosedByBroker, StreamLostError) as e:
                attempt += 1
                logger.error(f"Connection error: {str(e)}. Retrying {attempt}/{max_retries}")
                time.sleep(retry_delay)

            except Exception as e:
                logger.error(f"An error occurred while consuming: {str(e)}")
                break

    def next_batch(self) -> Iterable[MdMessage]:
        """
        Non-blocking: Return the next batch of messages, or an empty list if none are available.
        Messages are consumed in a separate thread and stored in the _messages list.
        """
        if self._messages:
            batch = self._messages[:]
            self._messages = []  # Clear the message buffer after returning
            return batch
        return []

    def next_awake(self) -> Optional[datetime]:
        """
        Controls when to next attempt to get input items.
        This method returns a time for when next to wake up (i.e., poll the queue again).
        Here we poll every second. The returned datetime is timezone-aware.
        """
        return datetime.now(timezone.utc) + timedelta(seconds=1)

    def snapshot(self) -> Set[str]:
        """
        Snapshot the current state of in-flight message IDs (unacknowledged messages).
        This ensures we can resume from the correct state if a checkpoint is restored.
        """
        logger.info(f"Taking snapshot of in-flight message IDs: {self._in_flight_msg_ids}")
        return self._in_flight_msg_ids

    def close(self):
        """
        Close the RabbitMQ connection when the dataflow finishes.
        """
        if self.channel.is_open:
            self.channel.stop_consuming()  # Stop the consumer thread
            self._consume_thread.join()  # Ensure the thread has stopped
            self.channel.close()
        logger.info(f"Closed RabbitMQ connection for queue: {self.queue_name}")


class RabbitMQSource(FixedPartitionedSource):
    """
    A source that creates partitions for RabbitMQ consumption.
    """
    def __init__(self, queue_name) -> None:
        self._queue_name = queue_name

    def list_parts(self) -> List[str]:
        """
        This method returns a list of partition names.
        Since we are using one queue, we return a single partition.
        """
        return ["single partition"]

    def build_part(
        self, now: datetime, for_part: str, resume_state: Optional[Set[str]] = None
    ) -> RabbitMQPartition:
        """
        Build a RabbitMQPartition that consumes from the specified queue.
        The partition can resume from a previous state (unacknowledged message IDs).
        """
        return RabbitMQPartition(queue_name=self._queue_name, resume_state=resume_state)
