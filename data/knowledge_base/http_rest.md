# HTTP Status Codes and REST APIs

## Common Success Status Codes

RESTful web services use standard HTTP status codes to communicate the outcome of client requests. A `200 OK` status indicates that a `GET`, `PUT`, or `PATCH` request succeeded and returned the requested representation.

A `201 Created` status means the server successfully fulfilled a request and created one or more new resources, typically in response to a `POST` request. Responses with `201 Created` commonly include a `Location` header pointing to the newly created resource URI.

A `204 No Content` status indicates that the server processed the request successfully, such as a `DELETE` operation, and intentionally returns an empty response body.

## Client and Server Error Codes

Client errors use the `4xx` range. `400 Bad Request` signals malformed syntax or invalid input parameters, `401 Unauthorized` indicates missing or invalid authentication credentials, `403 Forbidden` indicates the caller lacks permission, `404 Not Found` means the target resource does not exist, and `429 Too Many Requests` signals rate-limit enforcement.

Server-side failures use `5xx` codes such as `500 Internal Server Error` and `503 Service Unavailable`, which often trigger bounded client retries with exponential backoff for idempotent methods.
