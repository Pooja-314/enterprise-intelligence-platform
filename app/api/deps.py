"""FastAPI authentication dependencies."""
from typing import Optional
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.errors import AuthenticationError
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
