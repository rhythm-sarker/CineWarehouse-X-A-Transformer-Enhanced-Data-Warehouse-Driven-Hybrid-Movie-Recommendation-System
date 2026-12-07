import json
import redis
from app.core.config import settings

def cache_get(key):
    try:
        value = redis.Redis.from_url(settings.redis_url, decode_responses=True).get(key)
        return json.loads(value) if value else None
    except Exception:
        return None

def cache_set(key, value, ttl=600):
    try:
        redis.Redis.from_url(settings.redis_url, decode_responses=True).setex(
            key, ttl, json.dumps(value)
        )
    except Exception:
        pass
