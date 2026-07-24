## ---- builder: compiles the binaries and builds the IVF index offline ----
FROM golang:1.24-alpine AS builder
WORKDIR /src

COPY go.mod ./
COPY cmd ./cmd
COPY internal ./internal
COPY resources ./resources

# GOMAXPROCS capped as a precaution on this build host, which has shown
# WHEA_UNCORRECTABLE_ERROR crashes under sustained all-core load; our own
# preprocess goroutines are separately capped in internal/index/build.go.
ENV CGO_ENABLED=0 GOOS=linux GOARCH=amd64 GOMAXPROCS=4

RUN go build -ldflags="-s -w" -o /out/api ./cmd/api && \
    go build -ldflags="-s -w" -o /out/preprocess ./cmd/preprocess

# Heavy lifting (k-means + quantization over the reference dataset) happens
# here, at build time, with no CPU/memory constraints — never at runtime.
RUN /out/preprocess \
      -references resources/references.json.gz \
      -out /out/index.bin \
      -k 2048 \
      -iterations 15 \
      -sample 150000

## ---- final: minimal runtime image ----
FROM scratch
COPY --from=builder /out/api /api
COPY --from=builder /out/index.bin /data/index.bin

ENV INDEX_PATH=/data/index.bin
ENV PORT=9999
ENV NPROBE=32

EXPOSE 9999
ENTRYPOINT ["/api"]
