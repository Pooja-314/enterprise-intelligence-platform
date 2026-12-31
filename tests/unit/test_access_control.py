"""HTTP-level authentication, ownership and startup-configuration tests."""
import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.api import auth, deps
from app.config import DEFAULT_SECRET_KEY, Settings
from app.core.security import SecurityService
from app.db.models import DocumentChunk, User
from app.main import app

API = "/api/v1"
PUBLIC = {("POST", f"{API}/auth/login"), ("POST", f"{API}/auth/register"), ("GET", "/health")}


def _auth(user: User) -> dict:
    return {"Authorization": f"Bearer {SecurityService.create_access_token({'sub': user.id})}"}


@pytest.fixture
def alice_bob(db_session: Session):
    users = [User(username=n, email=f"{n}@test.local", hashed_password="x") for n in ("alice", "bob")]
    db_session.add_all(users)
    db_session.commit()
    return users


def _protected_routes():
    for path, methods in app.openapi()["paths"].items():
        for method in methods:
            if (method.upper(), path) not in PUBLIC:
                yield method.upper(), path


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path", sorted(_protected_routes()))
async def test_every_non_public_route_rejects_anonymous_and_spoofed_header(async_client, alice_bob, method, path):
    url = path.replace("{document_id}", "x").replace("{conversation_id}", "x")
    for headers in ({}, {"X-User-Id": str(alice_bob[0].id)}, {"Authorization": "Bearer a.b.c"}):
        response = await async_client.request(method, url, headers=headers)
        assert response.status_code == 401, (headers, response.text)


@pytest.mark.asyncio
async def test_users_cannot_reach_each_others_documents(async_client, db_session, alice_bob):
    alice, bob = map(_auth, alice_bob)
    text = b"The zephyr project budget is 4200 dollars."
    up = await async_client.post(f"{API}/documents/upload", headers=alice, files={"file": ("a.txt", text)})
    assert up.status_code == 201 and up.json()["status"] == "COMPLETED"
    doc_id = up.json()["document_id"]
    chunk_id = db_session.query(DocumentChunk.id).filter_by(document_id=doc_id).scalar()

    for method, suffix in (("GET", ""), ("GET", "/chunks"), ("DELETE", "")):
        assert (await async_client.request(method, f"{API}/documents/{doc_id}{suffix}", headers=bob)).status_code == 404
    assert (await async_client.get(f"{API}/documents", headers=bob)).json() == []

    async def post(path, body, who):
        return await async_client.post(f"{API}{path}", json=body, headers=who)

    for body in ({"query": "zephyr budget"}, {"query": "zephyr budget", "document_id": doc_id}):
        assert (await post("/rag/retrieve", body, bob)).json() == []
        assert len((await post("/rag/retrieve", body, alice)).json()) == 1
        assert (await post("/rag/query", body, bob)).json()["is_insufficient_evidence"] is True
        assert (await post("/agent/tools/knowledge_base_search", body, bob)).json()["total_retrieved"] == 0
    assert (await post("/agent/tools/document_analysis", {"document_id": doc_id}, bob)).status_code == 404
    report = await post("/agent/tools/generate_report", {"topic": "zephyr", "target_document_ids": [doc_id]}, bob)
    assert report.json()["citations"] == []
    verify = await post("/rag/verify", {"answer": "The zephyr budget is 4200 dollars.", "chunk_ids": [chunk_id]}, bob)
    assert "4200" not in str([c["evidence_snippet"] for c in verify.json()["claims"]])

    stats = (await async_client.get(f"{API}/dashboard/stats", headers=bob)).json()
    assert stats["documents"]["total"] == 0 and stats["documents"]["total_chunks"] == 0
    assert all(a["user_id"] == alice_bob[1].id for a in stats["recent_activity"])

    # The same bytes uploaded by Bob become his own document, not a pointer to Alice's.
    again = await async_client.post(f"{API}/documents/upload", headers=bob, files={"file": ("b.txt", text)})
    assert again.json()["is_duplicate"] is False and again.json()["document_id"] != doc_id
    assert (await async_client.get(f"{API}/documents/{doc_id}", headers=alice)).status_code == 200


@pytest.mark.asyncio
async def test_login_does_not_treat_input_as_a_pattern(async_client, db_session):
    db_session.add(User(username="carol", email="c@test.local", hashed_password=SecurityService.hash_password("pw-carol")))
    db_session.commit()
    assert (await async_client.post(f"{API}/auth/login", json={"username": "caro%", "password": "pw-carol"})).status_code == 401
    assert (await async_client.post(f"{API}/auth/login", json={"username": "Carol", "password": "pw-carol"})).status_code == 200


@pytest.mark.asyncio
async def test_oversized_upload_is_rejected(async_client, alice_bob, monkeypatch):
    monkeypatch.setattr("app.api.documents.settings.MAX_UPLOAD_SIZE_MB", 0)
    r = await async_client.post(f"{API}/documents/upload", headers=_auth(alice_bob[0]), files={"file": ("a.txt", b"abc")})
    assert r.status_code == 413


GOOD = dict(ENVIRONMENT="production", SECRET_KEY="k" * 40, ADMIN_PASSWORD="long-enough-pass",
            DATABASE_URL="postgresql://u:p@h/db", CORS_ORIGINS="https://app.example.com")


@pytest.mark.parametrize("bad", [
    {"SECRET_KEY": DEFAULT_SECRET_KEY}, {"SECRET_KEY": "short"}, {"SECRET_KEY": "replace_with_a_secure_random_secret_key"},
    {"ADMIN_PASSWORD": "change_this_admin_password_123!"}, {"CORS_ORIGINS": "*"},
])
@pytest.mark.parametrize("env", ["production", "Staging"])
def test_production_refuses_insecure_configuration(bad, env):
    with pytest.raises(ValidationError, match=next(iter(bad))):
        Settings(_env_file=None, **{**GOOD, **bad, "ENVIRONMENT": env})


def test_valid_production_and_default_development_configuration_load():
    assert Settings(_env_file=None, **GOOD).is_production
    assert not Settings(_env_file=None, ENVIRONMENT="development").is_production


@pytest.mark.asyncio
async def test_login_is_blocked_after_repeated_failures_even_with_the_right_password(async_client, db_session, monkeypatch):
    monkeypatch.setattr(auth, "_login_attempts", {})
    for name in ("dora", "erin"):
        db_session.add(User(username=name, email=f"{name}@test.local", hashed_password=SecurityService.hash_password("right-pw")))
    db_session.commit()

    async def login(username, password):
        response = await async_client.post(f"{API}/auth/login", json={"username": username, "password": password})
        return response.status_code

    # A successful login clears earlier failures.
    assert [await login("dora", "wrong") for _ in range(auth.MAX_LOGIN_FAILURES - 1)] == [401] * (auth.MAX_LOGIN_FAILURES - 1)
    assert await login("dora", "right-pw") == 200
    # The email and the username count against the same account.
    for i in range(auth.MAX_LOGIN_FAILURES):
        assert await login("dora" if i % 2 else "dora@test.local", "wrong") == 401
    assert await login("dora", "right-pw") == 429
    assert await login("erin", "right-pw") == 200
    # The block ends when the window has passed.
    monkeypatch.setattr(auth, "LOGIN_WINDOW_SECONDS", -1)
    assert await login("dora", "right-pw") == 200


@pytest.mark.asyncio
async def test_admin_email_cannot_be_registered(async_client):
    body = {"username": "mallory", "email": "Admin@enterprise.local", "password": "pw-mallory"}
    assert (await async_client.post(f"{API}/auth/register", json=body)).status_code == 400


@pytest.mark.asyncio
async def test_replaced_admin_password_stops_working_at_once(async_client, db_session, monkeypatch):
    monkeypatch.setattr(auth, "_login_attempts", {})
    old, new = "change_this_admin_password_123!", "a-new-admin-password"
    db_session.add(User(username="admin", email="admin@enterprise.local", role="admin",
                        hashed_password=SecurityService.hash_password(old)))
    db_session.commit()
    monkeypatch.setattr(auth.settings, "ADMIN_PASSWORD", new)

    async def login(username, password):
        return (await async_client.post(f"{API}/auth/login", json={"username": username, "password": password})).status_code

    for name in ("admin", "admin@enterprise.local"):
        assert await login(name, old) == 401
        assert await login(name, new) == 200
        assert await login(name, old) == 401


@pytest.mark.asyncio
async def test_heavy_requests_are_limited_per_user(async_client, alice_bob, monkeypatch):
    monkeypatch.setattr(deps, "_heavy_requests", {})
    monkeypatch.setattr(deps, "HEAVY_REQUEST_LIMIT", 2)
    alice, bob = map(_auth, alice_bob)

    async def search(who):
        return (await async_client.post(f"{API}/rag/retrieve", json={"query": "x"}, headers=who)).status_code

    assert [await search(alice) for _ in range(3)] == [200, 200, 429]
    # The limit covers all heavy routes together, and only this user.
    assert (await async_client.post(f"{API}/agent/run", json={"query": "x"}, headers=alice)).status_code == 429
    assert (await async_client.post(f"{API}/documents/upload", headers=alice, files={"file": ("a.txt", b"a")})).status_code == 429
    assert (await async_client.get(f"{API}/documents", headers=alice)).status_code == 200
    assert await search(bob) == 200


@pytest.mark.asyncio
async def test_overlong_input_and_oversized_documents_are_rejected(async_client, alice_bob, monkeypatch):
    monkeypatch.setattr(deps, "_heavy_requests", {})
    alice = _auth(alice_bob[0])
    for path, field in (("/rag/query", "query"), ("/rag/retrieve", "query"), ("/agent/run", "query"),
                        ("/agent/tools/knowledge_base_search", "query"), ("/agent/tools/generate_report", "topic")):
        r = await async_client.post(f"{API}{path}", json={field: "x" * 4001}, headers=alice)
        assert r.status_code == 422, path
    monkeypatch.setattr("app.ingestion.pipeline.settings.MAX_CHUNKS_PER_DOCUMENT", 2)
    rows = b"name\n" + b"\n".join(b"row%d" % i for i in range(3))
    r = await async_client.post(f"{API}/documents/upload", headers=alice, files={"file": ("a.csv", rows)})
    assert r.json()["status"] == "FAILED" and "too long" in r.json()["error_message"]
