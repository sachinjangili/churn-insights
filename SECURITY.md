# Security

This educational app is intended for loopback/local use. It does not need API keys or persist input profiles. Never load an untrusted joblib model. Use synthetic input examples when demonstrating the system, and add authentication, rate limits, request-size limits, HTTPS and monitoring before internet-facing deployment.

Dependency review (2026-12-30): updated FastAPI, Starlette, Uvicorn, Pydantic and pytest to patched compatible versions. The installed development environment was checked by pip-audit with no reported vulnerabilities in 32 packages; this is a point-in-time check, not a guarantee. Training reproduced the same metrics and all 16 tests passed.
