"""FastAPI authentication dependencies."""
import threading
import time
from typing import Dict, List, Optional
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.errors import AuthenticationError, RateLimitError
from app.core.security import SecurityService
from app.db.models import User
from app.db.session import get_db

# auto_error=False so a missing token raises our AuthenticationError (401), not FastAPI's 403.
bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    db: Session = Depends(get_db),
    token_auth: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> User:
    """Resolves the caller from a verified Bearer JWT. No other identity source is accepted."""
    if token_auth is None or not token_auth.credentials:
        raise AuthenticationError("Missing authentication token. Bearer JWT required.")

    payload = SecurityService.verify_token(token_auth.credentials)
    try:
        user_id = int(payload["sub"])
    except (KeyError, TypeError, ValueError):
        raise AuthenticationError("Token has no valid subject.")

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("User account does not exist or is deactivated.")
    return user


HEAVY_REQUEST_LIMIT = 30
HEAVY_REQUEST_WINDOW_SECONDS = 10 * 60
# shortcut: kept in memory per process, move to the database when running several workers.
_heavy_requests: Dict[int, List[float]] = {}
_heavy_lock = threading.Lock()


def limit_heavy_requests(user: User = Depends(get_current_user)) -> None:
    """Protects the CPU and the AI provider quota: uploads, searches and AI calls share one budget per user."""
    now = time.monotonic()
    with _heavy_lock:
        recent = [t for t in _heavy_requests.get(user.id, []) if t > now - HEAVY_REQUEST_WINDOW_SECONDS]
        if len(recent) >= HEAVY_REQUEST_LIMIT:
            raise RateLimitError("Too many requests. Try again in a few minutes.")
        _heavy_requests[user.id] = recent + [now]
