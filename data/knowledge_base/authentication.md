# Authentication and Authorization

## Authentication vs. Authorization

Authentication (AuthN) verifies *who* a user or service is before granting access to a system. Common authentication mechanisms include passwords paired with multi-factor verification, signed JSON Web Tokens (JWTs), OAuth 2.0 access tokens, and API keys transmitted over TLS.

Authorization (AuthZ) determines *what* an authenticated identity is permitted to do. Even after a caller's identity is confirmed, authorization policies enforce which endpoints, records, or tools that caller can read, modify, or execute.

## Access Control Models and Least Privilege

Role-Based Access Control (RBAC) assigns permissions to roles such as `viewer`, `editor`, or `admin`, while Attribute-Based Access Control (ABAC) evaluates user, resource, and environmental attributes at request time.

Security-critical services follow the principle of least privilege: every identity and service account receives only the minimum permissions required for its task, and credentials are stored in environment variables or secret managers rather than source code.
