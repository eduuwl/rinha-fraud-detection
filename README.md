# rinha-fraud-detection

A fraud-detection API built for the [Rinha de Backend 2026](https://github.com/zanfranceschi/rinha-de-backend-2026) challenge: given a card transaction, vectorize it into 14 dimensions, find its 5 nearest neighbors among a reference dataset of labeled transactions, and approve/deny based on how many of those neighbors are fraud.

> This edition's submissions are closed and official results are already published. This repo exists as a completed implementation of the challenge, not an active submission.

## How it works

- **Vectorization** (`internal/vectorize`): turns a transaction payload into the 14-dim normalized vector described in the challenge's `REGRAS_DE_DETECCAO.md`, using the embedded `normalization.json` / `mcc_risk.json` constants.
- **Index** (`internal/index`): an IVF (inverted-file) approximate nearest-neighbor index.
  - Offline (`cmd/preprocess`), the ~1M reference vectors are clustered into 2048 centroids via k-means, then quantized to `int16` and reordered into per-cluster contiguous blocks.
  - At query time, the request vector is compared against the 2048 centroids (float32) to pick the nearest `nProbe=32` clusters, then an exact int16 distance scan runs only over that cluster's vectors, keeping a running top-5.
  - Validated against true brute-force search on the same reference set: **99.9%+ agreement** at ~380µs/query (single core, unparallelized). See `cmd/validate`.
- **API** (`cmd/api`, `internal/httpapi`): exposes `GET /ready` and `POST /fraud-score` on port 9999.
- All preprocessing (k-means + quantization) happens at **Docker build time** — the runtime container only ever loads a prebuilt `index.bin` (~29MB) and serves requests.

## Running locally

```sh
docker compose up -d --build
curl http://localhost:9999/ready
curl -X POST http://localhost:9999/fraud-score -H "Content-Type: application/json" -d @payload.json
```

This brings up an nginx load balancer (pure round-robin, port 9999) in front of two API replicas, sized to fit the challenge's budget of **1 CPU / 350MB total**:

| service | cpus | memory |
|---|---|---|
| lb (nginx) | 0.05 | 20MB |
| api1 | 0.475 | 165MB |
| api2 | 0.475 | 165MB |

Measured idle memory is ~30MB per API instance and ~4MB for nginx — well under budget.

## Testing

The official k6 test kit (cloned from the upstream repo into `official/`, gitignored) was used for validation:

- **Smoke test** (`docker compose --profile smoke up`, 5 requests): 100% passed, avg latency ~1ms.
- **Full load test** (ramping to 1200 req/s over 120s): not completed on the dev machine used to build this — it has only 8GB RAM, and the k6 client itself was repeatedly OOM-killed by the WSL2/Docker Desktop VM before finishing. This is a local test-harness resource limit, not a constraint of the API/LB under test.
- `cmd/validate` independently measures IVF search quality against exact brute-force search on the project's own reference data (no test payloads used as reference data or fraud lookups, per the challenge rules).

## Project layout

```
cmd/
  api/         entrypoint: GET /ready, POST /fraud-score
  preprocess/  builds data/index.bin from resources/references.json.gz (build-time only)
  validate/    offline tool: IVF vs brute-force accuracy/latency measurement
internal/
  model/       request/response types
  vectorize/   payload -> 14-dim vector (embeds normalization.json, mcc_risk.json)
  index/       IVF index: build (k-means/quantize), format (binary I/O), search
  httpapi/     HTTP handlers
resources/     references.json.gz, mcc_risk.json, normalization.json (from the challenge repo)
nginx/         load balancer config
```

## License

MIT — see [LICENSE](LICENSE).
