# Prompt Injection and Basic AI Safety

## Direct and Indirect Prompt Injection

Prompt injection occurs when untrusted input manipulates a language model into overriding its system instructions, leaking sensitive context, or performing unauthorized actions. In direct prompt injection, the attacker places adversarial instructions directly in the user prompt.

In indirect prompt injection, malicious instructions are hidden inside external content such as retrieved knowledge-base documents, web pages, or emails that the application injects into the model context.

## Defensive Controls

Basic defenses against prompt injection include separating trusted system instructions from untrusted data, restricting tool access to an allowlisted registry with strict schema validation, enforcing least privilege on data retrieval, and verifying model outputs against policy checks.
