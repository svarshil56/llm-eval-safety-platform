# AI Eval Studio — System Architecture

## 1. Architectural Layers

```
┌─────────────────────────────────────────────────────────────────────────┐
│ React SPA (frontend/src/)                                               │
│ Vite · TypeScript · Tailwind · Recharts · React Router · TanStack Query │
│ • Public: /, /about, /docs                                              │
│ • Workspace: /app/overview, /app/playground, /app/evaluate,               │
│              /app/judge-reliability, /app/safety, /app/compare,         │
│              /app/datasets, /app/experiments, /app/reports, /app/settings│
│ • Persists ONLY non-secret UX mode ("beginner"|"advanced") in browser   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ HTTP JSON + HttpOnly Cookie (eval_studio_session)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ FastAPI REST Layer (backend/app/)                                       │
│ • SessionCredentialStore: In-memory TTL vault isolated by session_id    │
│ • OpenRouterCatalogService: Dynamic GET /models metadata & pricing      │
│ • BackgroundJobManager: ThreadPoolExecutor (max_workers=2) job tracker  │
│ • Strict Pydantic schemas + structured ErrorResponse handlers           │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Direct Python Imports (No Duplicate Logic)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Core Python Engine & Service Facades (src/eval_platform/, backend/app/) │
│ • providers (MockLLMProvider, OpenAICompatibleProvider, OpenRouter)     │
│ • datasets · evaluation · judge · rag · tools · safety · metrics        │
│ • intelligence (regression, failure_analysis, metamorphic, confidence)  │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Parameterized Transactions (No Secrets Stored)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ SQLite Persistence (data/eval_runs.sqlite3, Schema v3)                  │
│ V1: experiments, runs, evaluation_results, safety_runs, safety_results, │
│     reports                                                             │
│ V2: failure_reviews                                                     │
│ V3: metamorphic_runs, multiturn_safety_runs                             │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Dynamic Session Credential & Security Model

1. **Browser Entry & Transmission:** Users submit their OpenRouter or OpenAI-compatible API key inside `Settings -> Connect LLM Provider` over HTTP(S). Immediately upon `200 OK`, React clears the input state and never writes the key to `localStorage`, `sessionStorage`, or `VITE_*`.
2. **Server-Side Isolation:** `SessionCredentialStore` generates an opaque `secrets.token_urlsafe(32)` ID, stores credentials in memory with a 4-hour TTL (`14400s`), and attaches an `HttpOnly; SameSite=Lax` cookie (`eval_studio_session`). Two simultaneous browser clients hold strictly separate `session_id` records.
3. **Explicit Masking & Disconnect:** Responses contain only `masked_key` (e.g., `sk-or-...4f2a`). Clicking **Disconnect** deletes the credential from memory and disables `.env` developer fallback for that session.
4. **Honest Provider Failures:** Live OpenRouter errors (`400`, `401`, `402`, `403`, `404`, `429`, `504`, network failures) map directly to structured HTTP errors without secret reflection or silent mock substitution.

---

## 3. Production Multi-User Deployment Hardening Checklist

For a public cloud deployment beyond local single-node usage, add:
- **TLS / HTTPS Termination:** Enforce HTTPS (`Secure` flag on `eval_studio_session` cookie) behind Nginx, Caddy, or Cloud Load Balancer.
- **User Authentication & RBAC:** Integrate OAuth2 / OIDC before exposing workspace history (`experiments`, `runs`, `reports`) across tenants.
- **Encrypted Shared Session Store:** Replace in-memory `SessionCredentialStore` with KMS-encrypted Redis entries if running multiple Uvicorn workers (`--workers > 1`).
- **Rate Limiting & Quotas:** Add FastAPI/gateway per-IP and per-session rate limiting on `/api/evaluations/run`, `/api/compare/models`, and `/api/safety/run`.
- **Managed Database:** Migrate SQLite to PostgreSQL with tenant-scoped `user_id` columns on `experiments`, `runs`, `safety_runs`, and `reports`.
