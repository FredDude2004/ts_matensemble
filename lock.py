import json
import os
import socket
import time
import uuid


class DistributedJsonLock:

    def __init__(self, json_path, timeout=30, poll_interval=0.05):
        self.json_path = json_path
        self.lock_dir = f"{json_path}.lock"
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.owner_id = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex}"

    def __enter__(self):
        start_time = time.monotonic()
        while True:
            try:
                # Atomic operation across network filesystems
                os.mkdir(self.lock_dir)
                # Optional: write owner info for debugging stale locks
                with open(os.path.join(self.lock_dir, "owner"), "w") as f:
                    f.write(self.owner_id)
                return self
            except FileExistsError:
                if time.monotonic() - start_time > self.timeout:
                    raise TimeoutError(f"Could not acquire lock on {self.lock_dir}")
                time.sleep(self.poll_interval)

    def __exit__(self, exc_type, exc_val, exc_tb):
        owner_file = os.path.join(self.lock_dir, "owner")
        if os.path.exists(owner_file):
            os.remove(owner_file)
        if os.path.exists(self.lock_dir):
            os.rmdir(self.lock_dir)


def update_shared_json(json_path, data):
    temp_path = f"{json_path}.{uuid.uuid4().hex}.tmp"

    with open(temp_path, "w") as f:
        json.dump(data, f, indent=4)
        f.flush()
        os.fsync(f.fileno())

    os.replace(temp_path, json_path)


def update_shared_json_key(json_path, key, value):
    with DistributedJsonLock(json_path):
        # 1. Read existing data
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                data = json.load(f)
        else:
            data = {}

        # 2. Modify data
        data[key] = value

        # 3. Write to a temp file in the SAME directory, then atomically replace
        temp_path = f"{json_path}.{uuid.uuid4().hex}.tmp"
        with open(temp_path, "w") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())  # Ensure data is flushed to network storage

        os.replace(temp_path, json_path)
