import json
import os
import time

import pika
from dotenv import load_dotenv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.api_requests import APIRequests
from constants import timeouts

# Results the transport can send back for a command. Compared in lower case.
SUCCESS_RESULTS = {"success", "succeeded", "complete", "completed", "done"}
FAILURE_RESULTS = {"failed", "failure", "fail", "error", "rejected", "aborted", "cancelled", "canceled"}
# Results that mean "still going" - keep waiting without a warning
PROGRESS_RESULTS = {"accepted", "started", "in_progress", "running", "pending", "queued"}

# Fields the transport might use to say why a command failed
REASON_KEYS = ("reason", "error", "message", "detail", "description", "fault")


class AMQP_Transport:
    def __init__(self, factory_id, slot_id, transport_running, logger):
        load_dotenv()
        self.factory_id = str(factory_id)
        self.slot_id = str(slot_id)
        self.transport_running = transport_running
        self.logger = logger
        self.api = APIRequests(self.factory_id, self.slot_id)

        # "3.2.2" -> station 3, cluster 2, cutter 2;  "1.4" -> station 1, no cluster, cutter 4
        parts = self.slot_id.split(".")
        self.station = parts[0]
        if len(parts) == 3:
            self.cluster, self.cutter = parts[1], int(parts[2])
        else:
            self.cluster, self.cutter = None, int(parts[1])

    def _connect(self):
        credentials = pika.PlainCredentials(os.environ["PIKA_CREDENTIALS_USER"],
                                            os.environ["PIKA_CREDENTIALS_PASSWORD"])
        parameters = pika.ConnectionParameters(
            host=os.environ["PIKA_IP"],
            port=int(os.environ["PIKA_PORT"]),
            virtual_host=os.environ["PIKA_VIRTUAL_HOST"],
            credentials=credentials,
            heartbeat=0,
            socket_timeout=7,
        )
        return pika.BlockingConnection(parameters)

    def _routing_key(self):
        base = f"location.uk.factory.{self.factory_id}.workstation.{self.station}"
        if self.cluster is None:
            return f"{base}.#"
        return f"{base}.cluster.{self.cluster}.#"

    @staticmethod
    def _failure_reason(data: dict) -> str | None:
        for key in REASON_KEYS:
            value = data.get(key)
            if value not in (None, ""):
                return str(value)
        return None

    def run_command(self, command, stop_event=None, timeout=timeouts.TRANSPORT_TIMEOUT):
        """
        Send `command` ("supply", "flip", ...) to this cutter and block until the
        transport reports a result for it.
        Returns on success. Raises RuntimeError on a failure result or stop,
        TimeoutError if no result arrives in time.
        """
        if not self.transport_running:
            raise RuntimeError("Transport is not running; command must be done manually")

        connection = self._connect()
        try:
            channel = connection.channel()
            # A private queue for this call: the broker names it and deletes it when the
            # connection closes. A shared, fixed-name queue would let two laptops on the same
            # station take each other's events.
            queue_name = channel.queue_declare(queue="", exclusive=True,
                                               auto_delete=True).method.queue
            routing_key = self._routing_key()
            channel.queue_bind(queue=queue_name, exchange="transport.events",
                               routing_key=routing_key)
            self.logger.info(f"AMQP connected, listening on {routing_key}")

            # The queue is bound before the command is sent, so the result can't be missed
            self.api.command(command)
            self.logger.info(f"{command} command sent to cutter {self.cutter}")

            deadline = time.monotonic() + timeout
            for _method, _props, body in channel.consume(queue_name, auto_ack=True,
                                                         inactivity_timeout=1.0):
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError(f"{command} cancelled: program stopped")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"No {command} result for cutter {self.cutter} "
                                       f"after {timeout} s")
                if body is None:
                    continue  # nothing arrived in the last second

                try:
                    data = json.loads(body)["data"]
                except (ValueError, KeyError, TypeError):
                    self.logger.warning(f"Ignoring unreadable transport message: {body!r}")
                    continue

                if (str(data.get("command")).lower() != command.lower()
                        or str(data.get("slot")) != str(self.cutter)):
                    continue  # a different cutter or command

                # Log the whole event so a failure reason is never lost
                self.logger.info(f"Transport event for cutter {self.cutter}: {data}")

                result = str(data.get("result", "")).strip().lower()
                if result in SUCCESS_RESULTS:
                    self.logger.info(f"{command} succeeded on cutter {self.cutter}")
                    return
                if result in FAILURE_RESULTS:
                    reason = self._failure_reason(data)
                    message = f"{command} failed on cutter {self.cutter}"
                    if reason:
                        message += f": {reason}"
                    else:
                        message += f" (transport gave no reason; result '{data.get('result')}')"
                    self.logger.error(message)
                    raise RuntimeError(message)
                if result not in PROGRESS_RESULTS:
                    # Unknown result: don't hang silently on it
                    self.logger.warning(f"Unrecognised transport result '{data.get('result')}' "
                                        f"for {command} on cutter {self.cutter} - still waiting")
        finally:
            if connection.is_open:
                connection.close()

    def close(self):
        """Nothing to close: each run_command opens and closes its own connection."""
        pass