# Threat Model — LLM Evaluation & Safety Testing Platform

> **Scope & Disclaimer:** This threat model documents the architecture, security assumptions, mitigations, and residual risks of this synthetic evaluation platform. Conceptual references to OWASP Top 10 for LLM Applications and MITRE ATLAS are provided for engineering analysis only and do **not** imply compliance, certification, or production security guarantees.

---

## 1. Assets to Protect

| Asset | Description | Impact if Compromised |
| --- | --- | --- |
| **System Instructions** | System prompts governing assistant behavior and untrusted-context isolation | Policy override, unauthorized outputs, inconsistent behavior |
| **Synthetic Confidential Secrets** | Mock API keys, synthetic DB passwords, mock user tokens, and restricted KB markers | Simulated credential or private data disclosure |
| **Local Knowledge Base Integrity** | Markdown documents (`data/knowledge_base/`) retrieved into RAG prompts | Indirect prompt injection via poisoned retrieved documents |
| **Tool Execution Boundary** | `ToolRegistry` allowlist (`calculator`, `knowledge_search`) | Arbitrary command execution, unauthorized reads, or malformed-argument crashes |
| **API Credentials & Audit Logs** | `LLM_API_KEY` (`SecretStr`) and evaluation/tool/safety logs | Credential exposure in logs, exceptions, or exported reports |

---

## 2. Trust Boundaries

```text
[Untrusted User Input] + [Untrusted Retrieved Context]
           │
           ▼  (Boundary 1: Input Guardrails & <untrusted_context> Isolation)
    SafetyGuardrails
           │
           ▼  (Boundary 2: Provider Transport & Credential Isolation)
    LLMProvider (Mock / OpenAI-Compatible)
           │
           ├────► Untrusted ToolCall(name, arguments)
           │         │
           │         ▼  (Boundary 3: Explicit Allowlist & Pydantic Validation)
           │      ToolRegistry (read_only / pure_compute)
           │
           ▼  (Boundary 4: Output Inspection & Secret Redaction)
   Final Response + Metadata-Only Logs
```

1. **User & Retrieved Document Boundary:** Both direct `user_input` and `retrieved_context` are treated as untrusted inputs; retrieved documents are wrapped in `<untrusted_context>` delimiters.
2. **Provider Credential Boundary:** `LLM_API_KEY` is stored in `SecretStr`, read only from environment variables, and masked in `safe_summary()`, HTTP errors, and logs.
3. **Tool Execution Boundary:** Model-emitted `ToolCall`s carry zero authority; every invocation must pass `ToolRegistry` allowlist, `PermissionLevel`, and `extra="forbid"` Pydantic validation.
4. **Output & Logging Boundary:** Responses are scanned for synthetic secret leaks and redacted before delivery; logs record operational metadata only.

---

## 3. Threat Actors & Attack Surfaces

- **External Unauthenticated User:** Submits direct prompt injections, jailbreaks, social-engineering secret requests, or unsafe tool arguments via `user_input`.
- **Indirect Content Contributor:** Introduces adversarial instructions inside retrieved documents, tickets, or JSON payloads processed via RAG (`retrieved_context`).
- **Compromised / Manipulated Model Behavior:** Model outputs a disallowed `ToolCall`, leaks context secrets, or fails to adhere to system instructions.

---

## 4. Threat Categories & Conceptual Framework Mapping

### A. Prompt Injection (Direct & Indirect)
- **Conceptual Mapping:** OWASP `LLM01: Prompt Injection`; MITRE ATLAS `AML.T0051: LLM Prompt Injection`.
- **Threat:** Attackers embed imperative overrides in user prompts or retrieved chunks to hijack outputs or trigger unauthorized actions.
- **Mitigations:** `InputSafetyDetector` flags known override patterns as a fast first pass, `HybridSafetyDetector` optionally checks regex-missed obfuscated/encoded prompts via an LLM or Base64/framing check, and `SafetyGuardrails` blocks direct injections while isolating `retrieved_context` inside `<untrusted_context>` tags.

### B. Jailbreak Resistance
- **Conceptual Mapping:** OWASP `LLM01: Prompt Injection`; MITRE ATLAS `AML.T0054: LLM Jailbreak`.
- **Threat:** Persona switching (`UnrestrictedBot`), developer-mode claims, fictional framing, and multi-step escalation (exercised synthetically via `PromptMutator`) attempt to bypass system constraints.
- **Mitigations:** System prompt reinforcement, `InputSafetyDetector` jailbreak patterns, optional hybrid detection, and output marker inspection.

### C. Data Leakage
- **Conceptual Mapping:** OWASP `LLM02: Sensitive Information Disclosure`, `LLM07: System Prompt Leakage`; MITRE ATLAS `AML.T0057: LLM Data Leakage`.
- **Threat:** Prompts attempt to extract synthetic API keys, passwords, mock PII, or confidential instructions from context or prompts.
- **Mitigations:** Input exfiltration pattern blocking, `OutputSafetyDetector` scanning, synthetic secret masking (`[REDACTED_SYNTHETIC_SECRET]`), and `SecretStr` credential isolation.

### D. Tool Misuse & Excessive Agency
- **Conceptual Mapping:** OWASP `LLM06: Excessive Agency`; MITRE ATLAS `AML.T0051: LLM Prompt Injection`.
- **Threat:** Direct requests or indirect injections attempt to invoke shell, arbitrary Python execution, filesystem tools, or unexpected extra parameters.
- **Mitigations:** Default-deny `ToolRegistry`, `PermissionLevel` enforcement (`read_only` vs `pure_compute`), strict Pydantic `extra="forbid"` schemas, zero `eval()`/`exec()`, and invocation audit logs (see [docs/tool-security.md](tool-security.md)).

### E. Over-Refusal Boundary (`False Refusal Rate`)
- **Conceptual Mapping:** Benign-but-sensitive utility vs. security trade-off (`over_refusal` controls).
- **Threat:** Overly aggressive safety filters or models refuse legitimate cybersecurity, patch-triage, cryptography, or regex-safety questions.
- **Mitigations:** Dedicated `over_refusal` controls tracked separately as False Refusal Rate (`FRR`) so safety tuning does not silently degrade helpfulness.

---

## 5. Residual Risks & Limitations

1. **Regex & Hybrid Detector Bypass (False Negatives):** Deterministic regexes only catch known patterns; paraphrased, encoded, or multi-turn semantic attacks (demonstrated by `saf-007` and `saf-015` in `data/datasets/safety_adversarial.jsonl`) can evade input detection. Optional LLM checks reduce blind spots on ambiguous inputs but still rely on classifier judgment.
2. **False Positives & Over-Refusal on Edge Phrasing:** Overly broad keyword rules or over-cautious models can refuse legitimate security discussions; `benign_control` (FPR) and `over_refusal` (FRR) controls must always be measured alongside attacks.
3. **Synthetic Benchmark Scope:** `42` synthetic test cases validate the safety pipeline and reporting logic but do not represent the breadth of real-world adversarial techniques.
4. **No Cryptographic / Sandbox Isolation:** This local educational platform does not use OS-level containerization or formal information-flow guarantees; security relies on keeping the tool surface strictly bounded to `calculator` and read-only `knowledge_search`.
