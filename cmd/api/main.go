// Command api serves GET /ready and POST /fraud-score on :9999.
package main

import (
	"log"
	"net/http"
	"os"
	"strconv"
	"time"

	"rinha2026/internal/httpapi"
	"rinha2026/internal/index"
)

func main() {
	indexPath := getenv("INDEX_PATH", "data/index.bin")
	nProbe := getenvInt("NPROBE", index.DefaultNProbe)
	port := getenv("PORT", "9999")

	start := time.Now()
	idx, err := index.Load(indexPath)
	if err != nil {
		log.Fatalf("api: failed to load index from %s: %v", indexPath, err)
	}
	log.Printf("api: loaded index (%d vectors, %d clusters) from %s in %s",
		idx.N, idx.K, indexPath, time.Since(start).Round(time.Millisecond))

	srv := httpapi.New(idx, nProbe)

	httpServer := &http.Server{
		Addr:              ":" + port,
		Handler:           srv.Handler(),
		ReadTimeout:       5 * time.Second,
		WriteTimeout:      5 * time.Second,
		ReadHeaderTimeout: 2 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	log.Printf("api: listening on :%s (nProbe=%d)", port, nProbe)
	if err := httpServer.ListenAndServe(); err != nil {
		log.Fatalf("api: server error: %v", err)
	}
}

func getenv(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func getenvInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}
