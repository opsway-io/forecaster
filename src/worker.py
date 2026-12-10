import json
import os
import socket
import time

import redis

from src.train import train_forecaster_for_monitor

STREAM_KEY = "TrainForecasterTask"
GROUP_NAME = "forecaster_group"
PEL_MIN_IDLE_MS = int(os.getenv("FORECASTER_PEL_MIN_IDLE_MS", "120000"))
PEL_MAX_DELIVERIES = int(os.getenv("FORECASTER_PEL_MAX_DELIVERIES", "5"))


def get_consumer_name() -> str:
    return (
        os.getenv("FORECASTER_CONSUMER_NAME", "").strip()
        or socket.gethostname()
        or "forecaster_worker"
    )


def get_redis_client():
    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    redis_password = os.getenv("REDIS_PASSWORD", "") or None
    sentinel_mode = os.getenv("REDIS_SENTINEL_MODE", "false").lower() in ("true", "1", "yes")
    master_name = os.getenv("REDIS_MASTER_NAME", "mymaster")

    if sentinel_mode:
        from redis.sentinel import Sentinel

        sentinel = Sentinel([(redis_host, redis_port)], socket_timeout=5.0, password=redis_password)
        return sentinel.master_for(master_name, socket_timeout=10.0, password=redis_password, decode_responses=True)

    return redis.Redis(host=redis_host, port=redis_port, password=redis_password, decode_responses=True)


def process_message(r, stream_key: str, group_name: str, msg_id: str, msg_data: dict) -> bool:
    """Process a single stream message. Only ACKs on successful training or non-retryable poison payloads."""
    print(f"Received message: {msg_id} - {msg_data}")

    if not msg_data:
        r.xack(stream_key, group_name, msg_id)
        return True

    try:
        payload_str = msg_data.get("payload") or msg_data.get("data") or list(msg_data.values())[0]
        payload = json.loads(payload_str)
    except Exception as e:
        print(f"Malformed JSON in message {msg_id}: {e}; acknowledging poison message")
        r.xack(stream_key, group_name, msg_id)
        return False

    monitor_id = payload.get("monitor_id")
    team_id = payload.get("team_id")
    if monitor_id is None:
        print(f"Missing monitor_id in payload for message {msg_id}; acknowledging")
        r.xack(stream_key, group_name, msg_id)
        return False

    try:
        train_forecaster_for_monitor(
            int(monitor_id),
            team_id=int(team_id) if team_id is not None else None,
        )
    except Exception as e:
        print(f"Error training forecaster for message {msg_id} (leaving unacked for retry): {e}")
        return False

    r.xack(stream_key, group_name, msg_id)
    return True


def recover_pending_messages(
    r,
    stream_key: str,
    group_name: str,
    consumer_name: str,
    min_idle_ms: int = PEL_MIN_IDLE_MS,
    max_deliveries: int = PEL_MAX_DELIVERIES,
) -> int:
    """Reclaim idle pending entries from the PEL via XAUTOCLAIM on startup / periodically."""
    recovered = 0
    start_id = "0-0"
    for _ in range(20):
        try:
            res = r.xautoclaim(
                stream_key,
                group_name,
                consumer_name,
                min_idle_time=min_idle_ms,
                start_id=start_id,
                count=10,
            )
        except Exception as e:
            print(f"PEL recovery XAUTOCLAIM skipped/failed: {e}")
            return recovered

        if not res or len(res) < 2:
            break
        next_start, messages = res[0], res[1]
        if not messages:
            break

        for msg_id, msg_data in messages:
            # Guard against poison messages exceeding max delivery count
            try:
                pending = r.xpending_range(stream_key, group_name, min=msg_id, max=msg_id, count=1)
                if pending and int(pending[0].get("times_delivered", 0)) > max_deliveries:
                    print(f"Dropping poison message {msg_id} after exceeding {max_deliveries} deliveries")
                    r.xack(stream_key, group_name, msg_id)
                    continue
            except Exception:
                pass

            process_message(r, stream_key, group_name, msg_id, msg_data)
            recovered += 1

        if not next_start or next_start == "0-0":
            break
        start_id = next_start
    return recovered


def main():
    r = get_redis_client()

    stream_key = STREAM_KEY
    group_name = GROUP_NAME
    consumer_name = get_consumer_name()

    while True:
        try:
            r.xgroup_create(stream_key, group_name, id="0", mkstream=True)
            break
        except redis.exceptions.ResponseError as e:
            if "BUSYGROUP" in str(e):
                break
            print(f"Redis error creating group: {e}, retrying in 5s...")
            time.sleep(5)
            r = get_redis_client()
        except Exception as e:
            print(f"Failed to connect to Redis to create group: {e}, retrying in 5s...")
            time.sleep(5)
            r = get_redis_client()

    print(f"Listening to Redis stream '{stream_key}' as group '{group_name}', consumer '{consumer_name}'...")

    # Recover any pending messages from crashed workers on startup
    recover_pending_messages(r, stream_key, group_name, consumer_name)
    last_pel_check = time.monotonic()

    while True:
        try:
            if time.monotonic() - last_pel_check >= 60.0:
                recover_pending_messages(r, stream_key, group_name, consumer_name)
                last_pel_check = time.monotonic()

            # Block for 5 seconds waiting for a new message
            messages = r.xreadgroup(group_name, consumer_name, {stream_key: ">"}, count=1, block=5000)

            for _stream, msg_list in messages:
                for msg_id, msg_data in msg_list:
                    process_message(r, stream_key, group_name, msg_id, msg_data)

        except redis.exceptions.ConnectionError:
            print("Redis connection error, retrying in 5s...")
            time.sleep(5)
            r = get_redis_client()
        except Exception as e:
            print(f"Unexpected error: {e}")
            time.sleep(5)


if __name__ == "__main__":
    main()
