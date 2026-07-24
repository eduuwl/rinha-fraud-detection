// Command preprocess builds the offline IVF index from references.json.gz.
// It is meant to run at Docker build time (or manually), never at runtime.
package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"rinha2026/internal/index"
)

func main() {
	references := flag.String("references", "resources/references.json.gz", "path to references.json.gz")
	out := flag.String("out", "data/index.bin", "output path for the built index")
	k := flag.Int("k", 2048, "number of IVF clusters")
	iterations := flag.Int("iterations", 15, "kmeans training iterations")
	sample := flag.Int("sample", 150_000, "kmeans training sample size")
	seed := flag.Int64("seed", 42, "rng seed")
	flag.Parse()

	start := time.Now()

	vectors, labels, n, err := index.LoadReferences(*references)
	if err != nil {
		fmt.Fprintln(os.Stderr, "preprocess: load references:", err)
		os.Exit(1)
	}

	centroids, offsets, qVectors, rLabels := index.Build(vectors, labels, n, index.BuildParams{
		K:          *k,
		Iterations: *iterations,
		SampleSize: *sample,
		Seed:       *seed,
	})

	if err := os.MkdirAll(dirOf(*out), 0o755); err != nil {
		fmt.Fprintln(os.Stderr, "preprocess: mkdir:", err)
		os.Exit(1)
	}

	if err := index.Write(*out, centroids, offsets, qVectors, rLabels, n, *k); err != nil {
		fmt.Fprintln(os.Stderr, "preprocess: write index:", err)
		os.Exit(1)
	}

	fmt.Fprintf(os.Stderr, "preprocess: done in %s — %d vectors, %d clusters, wrote %s\n",
		time.Since(start).Round(time.Second), n, *k, *out)
}

func dirOf(path string) string {
	for i := len(path) - 1; i >= 0; i-- {
		if path[i] == '/' || path[i] == '\\' {
			return path[:i]
		}
	}
	return "."
}
