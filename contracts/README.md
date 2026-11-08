# Service contract version 1.0

The team implementation guide in `docs/` is the source for this contract. The message models in `models.py` enforce strict fields and finite scores. JSON schemas and examples are exported from those models. All owners should review shared changes before merging.

Requests and responses are UTF-8 JSON. Each request includes `schema_version`, a lowercase canonical UUID `job_id`, a distinct lowercase UUID `request_id`, and endpoint-specific `input`. Responses echo the IDs and schema version and include `operation`, `status`, `duration_ms`, `result`, `warnings`, and `error`. Unknown fields are rejected.

| Operation | Route | Input |
| --- | --- | --- |
| `message.analyze` | `POST :8011/v1/message/analyze` | `text`, `eml`, or `image` |
| `scanner.scan` | `POST :8012/v1/scanner/scan` | `apk`, `repo_zip`, or `file` |
| `url.classify` | `POST :8013/v1/url/classify` | One HTTP(S) URL |
| `explanation.generate` | `POST :8013/v1/explanations/generate` | Sanitized findings and limitations |
| Health | `GET /healthz` on each service | No body |

`ok` has a result and `error=null`. `partial` retains useful results, has at least one warning, and `error=null`. `error` has `result=null` and an error object containing `code`, `message`, and Boolean `retryable`. Execution outcomes use HTTP 200. Invalid input uses 422; byte or pixel limits use 413. Invalid or unavailable IDs are null in validation errors. Health is HTTP 200 with `{"status":"ok"}` only when required artifacts and dependencies are ready; otherwise 503 with `{"status":"unavailable"}`.

File references are opaque 32-character lowercase hexadecimal artifact IDs. Resolve only `JOBS_ROOT/<job_id>/<artifact_id>`; reject missing files and symlinks. Text limit: 256 KiB UTF-8. EML: 2 MiB. Images: PNG/JPEG, 10 MiB, 20 megapixels. Retain at most 20 distinct HTTP(S) links in first occurrence order. Never follow extracted URLs.

Common evidence includes sanitized excerpts of at most 240 characters, relative paths or null, 1-based line numbers or null, and original image pixel boxes or null. Boxes are `[x_min,y_min,x_max,y_max]` with exclusive upper bounds. Message findings use stable IDs `msg-1`, `msg-2`, and so on. Scores are model signals; they do not certify safety.

Scanner and URL/explanation owners implement their full result schemas from their sections of the guide before integration. Their implementation is not supplied by the message branch.
