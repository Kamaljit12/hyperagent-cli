"""
RQ worker entrypoint.

Run with:
  python -m agent_service.worker

Or via Docker:
  rq worker agent-jobs --url redis://redis:6379/0
"""

import logging
import redis
from rq import Worker

from .config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main():
    conn = redis.from_url(settings.redis_url)
    worker = Worker(["agent-jobs"], connection=conn)
    worker.work()


if __name__ == "__main__":
    main()
