"""Drives a running backend through its memory-heavy paths. Used by CI against the image capped at 512 MB.

Usage: python scripts/memory_check.py http://localhost:10000
Exits non-zero if any step fails. It calls no LLM unless the server has keys.
"""

import json
import sys
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

import pymupdf

BASE = sys.argv[1].rstrip("/")
API = f"{BASE}/api/v1"
WORDS = "The supplier must confirm every delivery date in writing before the warehouse accepts the goods. "


def call(method, url, token=None, body=None, content_type="application/json"):
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    headers = {"Content-Type": content_type}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def upload(token, filename, content):
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    result = call("POST", f"{API}/documents/upload", token, body, f"multipart/form-data; boundary={boundary}")
    assert result["status"].upper() == "COMPLETED", result
    return result["total_chunks"]


def report(step):
    health = call("GET", f"{BASE}/health")
    print(f"{step:34s} rss {health['embeddings']['process_rss_mb']:6.0f} MB  model {health['embeddings']['status']}", flush=True)
    return health


def main():
    health = report("started")
    assert health["database"]["connected"], "database not connected"
    assert not health["embeddings"]["is_loaded"], "the model must not be loaded before it is needed"

    try:
        call("GET", f"{API}/documents")
        raise AssertionError("documents are readable without login")
    except urllib.error.HTTPError as error:
        assert error.code == 401, error.code

    name = f"mem{uuid.uuid4().hex[:8]}"
    password = uuid.uuid4().hex
    call("POST", f"{API}/auth/register", body={"username": name, "email": f"{name}@example.com", "password": password})
    token = call("POST", f"{API}/auth/login", body={"username": name, "password": password})["access_token"]
    report("registered and logged in")

    search = {"query": "delivery date in writing", "top_k": 5}
    with ThreadPoolExecutor(4) as pool:  # simultaneous first use of the model
        list(pool.map(lambda _: call("POST", f"{API}/rag/retrieve", token, search), range(4)))
    report("4 simultaneous first searches")

    pdf = pymupdf.open()
    for _ in range(20):
        pdf.new_page().insert_textbox((50, 50, 550, 800), WORDS * 25)
    print("  PDF chunks:", upload(token, "contract.pdf", pdf.tobytes()))
    report("PDF upload")
    rows = "".join(f"{i},Supplier {i},{i * 10}\n" for i in range(200))
    print("  CSV chunks:", upload(token, "suppliers.csv", f"id,name,amount\n{rows}".encode()))
    report("CSV upload")

    paragraphs = "\n\n".join(f"Clause {i}. {WORDS * 4}" for i in range(400)).encode()
    with ThreadPoolExecutor(3) as pool:
        big = pool.submit(upload, token, "large.txt", paragraphs)
        list(pool.map(lambda _: call("POST", f"{API}/rag/retrieve", token, search), range(4)))
        print("  Large text chunks:", big.result())
    report("large upload during searches")

    longest = {"query": (WORDS * 50)[:4000], "top_k": 25}  # fills the model's 512-token window
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: call("POST", f"{API}/rag/retrieve", token, longest), range(4)))
    report("4 longest searches at once")

    results = call("POST", f"{API}/rag/retrieve", token, search)
    assert results and results[0]["document_title"], "search returned nothing"
    report("final search")


if __name__ == "__main__":
    main()
