# Tool Execution Security Model

## Trust Boundary

In an LLM-powered application, the boundary between **untrusted model output** and **local system execution** is a primary security boundary:

```text
User / Retrieved Data (Untrusted)
        │
        ▼
   LLMProvider.generate()
        │   emits ToolCall(id, name, arguments)   [UNTRUSTED REQUEST]
        ▼
════════════════════ TRUST BOUNDARY ════════════════════
        │
        ▼
   ToolRegistry.execute_tool_call()
     1. Allowlist check (is tool registered?)
     2. Permission check (is permission_level authorized?)
     3. Pydantic schema check (strict types, no extra keys)
     4. Safe execution (no eval/exec, read-only KB, finite math)
     5. Metadata audit log (ToolInvocationLog)
        │
        ▼
   ToolExecutionResult                            [AUTHORIZED RESULT]
```

## Tool Request vs. Authorized Tool Execution

- **Tool Request (`ToolCall`):** A declarative suggestion produced by an LLM (`name` + `arguments` dictionary). It carries zero execution authority.
- **Authorized Tool Execution (`ToolExecutionResult`):** The outcome of passing a `ToolCall` through `ToolRegistry`, which verifies the tool's identity, checks its `PermissionLevel`, validates every argument against a strict Pydantic schema (`extra="forbid"`), executes the bounded implementation, and emits an audit log.

## Why LLM Tool Requests Are Untrusted

1. **Prompt Injection & Indirect Injection:** Untrusted user prompts or poisoned retrieved documents can trick a model into requesting dangerous tools (`shell`, `write_file`, `http_request`) or supplying unexpected parameters.
2. **Model Hallucination & Type Drift:** Even without an attacker, models frequently invent non-existent tool names, omit required arguments, pass extra keys, or supply strings where numbers are expected.
3. **Lack of Native Authorization:** Language models do not enforce RBAC or least privilege; authorization must live deterministically outside the model.

## Why Explicit Allowlisting Is Necessary

- **Deny-by-default posture:** Only tools explicitly registered with `ToolRegistry.register()` can run. Any unknown tool (such as `shell`, `python_exec`, or `delete_file`) is immediately rejected with `permission_decision="denied"` and `error_category="unknown_tool"`.
- **Capability isolation:** Each registered tool declares a minimal `PermissionLevel` (`read_only` or `pure_compute`). A registry configured for `read_only` tasks refuses even registered `pure_compute` tools with `error_category="permission_denied"`.
- **No dynamic code execution:** `CalculatorTool` dispatches strictly over an explicit enum-to-operator map (`add`, `subtract`, `multiply`, `divide`) and never invokes `eval()` or `exec()`. `KnowledgeSearchTool` exposes only read-only retrieval over the Phase 3 `TFIDFRetriever`.

## Argument Validation and Safe Failure Handling

- Every tool binds a Pydantic `BaseModel` configured with `ConfigDict(extra="forbid")`.
- Missing fields, unexpected extra fields, wrong types (including booleans or strings passed as numbers), `NaN`/`Infinity`, and blank queries are rejected before `tool.run()` is ever called (`execution_status="rejected"`, `error_category="validation_error"`).
- Runtime failures such as division by zero raise `ToolExecutionError`, which the registry converts into a structured `ToolExecutionResult(success=False, execution_status="error")` without exposing Python stack traces or internal file paths.
- Every attempt—allowed, rejected, or failed—writes a `ToolInvocationLog` containing only operational metadata (`invocation_id`, `tool_name`, `timestamp`, `permission_decision`, `execution_status`, `latency_ms`, `error_category`), never API keys or secrets.
