"""
services/auth.py : the ONLY place that decides who the caller is.

Verifies the Clerk session token sent in the `Authorization: Bearer <token>` header and
returns the Clerk user id (the token's `sub` claim). Nothing the browser puts in the body is trusted.

pip install clerk-backend-api
.env (read through config.Settings, which must declare these three fields):
  CLERK_SECRET_KEY=sk_...
  CLERK_JWT_KEY=-----BEGIN PUBLIC KEY-----...   (strongly recommended: no network call at all. Dashboard > API keys > Show JWT public key > PEM; verifies locally)
  CLERK_AUTHORIZED_PARTIES=http://localhost:3000,https://your-app.com   (your frontend origins)
"""
import asyncio

from clerk_backend_api import AuthenticateRequestOptions, authenticate_request
from fastapi import HTTPException, Request

from config import settings


def _options() -> AuthenticateRequestOptions:
    parties = [p.strip() for p in settings.clerk_authorized_parties.split(",") if p.strip()]
    return AuthenticateRequestOptions(
        secret_key=settings.clerk_secret_key,
        jwt_key=settings.clerk_jwt_key or None,
        authorized_parties=parties or None,
        accepts_token=["session_token"],
    )


async def require_user_id(request: Request) -> str:
    """FastAPI dependency: returns the verified Clerk user id, or answers 401."""
    # authenticate_request is synchronous and may call the network: keep it off the event loop
    state = await asyncio.to_thread(authenticate_request, request, _options())
    if not state.is_signed_in or not state.payload or not state.payload.get("sub"):
        raise HTTPException(
            status_code=401,
            detail=state.reason.name if getattr(state, "reason", None) else "unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return state.payload["sub"]