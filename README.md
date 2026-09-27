# Julia SystemOne API

A CPU FastAPI service that exposes Julia-1 through `POST /v1/systemone`, using
the Jev SystemOne request and answer field names. It does not implement chat or
responses endpoints and has no client authentication; LiteLLM owns API keys and
the Kubernetes service is internal.

## Runtime

- Python 3.12 and the official Julia-1 package are used. The package source,
  tokenizer, and model configuration are pinned to Hugging Face revision
  `a85b127321d580d65176c89ced8273f305745d85` in the image build.
- The image installs the PyTorch CPU wheel and does not contain model weights.
  The 550.5 MiB `model.safetensors` file is downloaded once on a cache miss to a
  dedicated Ceph RBD PVC using the existing llm-gateway Hugging Face cache
  script. Pod restarts reuse that persistent file; image rebuilds do not
  redownload it. Keeping weights out of the image avoids repeatedly building,
  pushing, and pulling a large layer while the PVC survives normal rollouts.
- The model is loaded once during process startup with CPU inference,
  `strict_encoding=True`, `max_length=8192`, and `head_length=512`. One inference
  executor thread owns the model load and all predictions, so requests never
  call the instance concurrently and CPU work does not block the event loop.
- `JULIA_CPU_THREADS` defaults to `4`; keep it at or below the Kubernetes CPU
  limit. The deployment sets both to four. `JULIA_MAX_LENGTH` and
  `JULIA_HEAD_LENGTH` are also configurable.
- The container runs as UID/GID 10001 with a read-only root filesystem. It uses
  `/tmp` for temporary data, a small `emptyDir` to assemble the checkpoint view,
  and the PVC for the weights.

## API

```json
{
  "model": "julia-1",
  "state": "I was charged twice for the same order.",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this request?",
      "criteria": {
        "billing": "Billing and payment disputes",
        "shipping": "Shipping and delivery",
        "access": "Account access and login"
      }
    },
    "urgency": {
      "type": "score",
      "instructions": "How urgent is the request?",
      "criteria": ["Routine", "Soon", "Immediate"]
    },
    "duplicate": {
      "type": "noul",
      "instructions": "Does this report a duplicate charge?"
    }
  }
}
```

`state` may be a nonempty string, JSON object, or JSON array. The model runtime
serializes JSON state without ASCII escaping. `questions` is a nonempty object
of named `choice`, `score`, and `noul` questions. Choice criteria map caller IDs
to descriptions; score criteria are ordered descriptions. Noul criteria are
optional; when supplied they must map exactly `false` and `true` to descriptions.
The API enforces Julia's 2–20 option limit and returns 422 when strict model
encoding detects marker injection, a long option, or context overflow.

Successful answers retain Julia's full-precision `probabilities`, caller-defined
choice ID, expected zero-based score index, and noul probability of `true`. The
response uses Jev's `model` and `answers` envelope. Choice and score expose
`confidence` as the same unrounded top probability Julia returns as
`max_probability`; score answers include an ordered `legend` derived from the
request rubric.

## Known compatibility differences

- Julia does not report token `usage`; the response omits it rather than
  estimating it.
- The API accepts only `model: "julia-1"`, supported question types, and the
  documented fields. Other Jev model IDs or extension fields are rejected.
- Model validation and strict encoding errors return an OpenAI-style
  `error.message`, `error.type`, and `error.code` envelope. Jev's public API
  reference gives example success payloads but does not specify a complete
  validation-error schema.
- Julia is not generative. LiteLLM lists `julia-1` in `/v1/models` because its
  current model registry is `model_list`; LiteLLM requires a provider entry for
  that listing. It is marked in `model_info.metadata` as SystemOne-only, and
  the Julia API has no `/v1/chat/completions` route, so chat requests do not
  return a completion.

## Endpoints and operations

- `POST /v1/systemone`
- `GET /health/live`: 200 while the process is alive.
- `GET /health/ready`: 200 only after model loading completes; otherwise 503.

The API logs one JSON object per request to stdout with request ID, endpoint,
model, question count, inference and total latency, and HTTP status. Request
state, instructions, criteria, answers, and probabilities are not logged.

Build locally with `docker build -t julia-systemone-api:dev .`. The CI workflow
runs the API schema tests and publishes `ghcr.io/<owner>/<repo>:api-<commit>` on
pushes to `main`.
