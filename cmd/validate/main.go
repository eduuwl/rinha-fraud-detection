// Command validate measures IVF search quality against exact brute-force
// search on our own reference set, and separately reports agreement against
// the official test-data.json labels (informational only — those labels may
// have been generated from a different references.json.gz revision, judging
// by the checksum embedded in that file not matching our copy).
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"sync"
	"time"

	"rinha2026/internal/index"
	"rinha2026/internal/model"
	"rinha2026/internal/vectorize"
)

type testEntry struct {
	Request            model.Request `json:"request"`
	ExpectedApproved   bool          `json:"expected_approved"`
	ExpectedFraudScore float64       `json:"expected_fraud_score"`
}

type testData struct {
	ReferencesChecksum string      `json:"references_checksum_sha256"`
	Entries            []testEntry `json:"entries"`
}

func bruteForce(vectors []float32, labels []uint8, n int, q [index.Dims]float32) int {
	type cand struct {
		d float32
		l uint8
	}
	var top [5]cand
	filled := 0
	for i := 0; i < n; i++ {
		off := i * index.Dims
		var d float32
		for j := 0; j < index.Dims; j++ {
			diff := q[j] - vectors[off+j]
			d += diff * diff
		}
		if filled < 5 {
			top[filled] = cand{d, labels[i]}
			filled++
			if filled == 5 {
				sort.Slice(top[:], func(a, b int) bool { return top[a].d < top[b].d })
			}
			continue
		}
		if d >= top[4].d {
			continue
		}
		pos := 4
		for pos > 0 && top[pos-1].d > d {
			top[pos] = top[pos-1]
			pos--
		}
		top[pos] = cand{d, labels[i]}
	}
	fraud := 0
	for i := 0; i < filled; i++ {
		if top[i].l == 1 {
			fraud++
		}
	}
	return fraud
}

func main() {
	indexPath := flag.String("index", "data/index.bin", "index.bin path")
	refsPath := flag.String("references", "resources/references.json.gz", "references.json.gz path")
	testDataPath := flag.String("testdata", "official/test/test-data.json", "test-data.json path")
	sampleN := flag.Int("n", 3000, "number of queries to sample")
	flag.Parse()

	idx, err := index.Load(*indexPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "load index:", err)
		os.Exit(1)
	}
	vectors, labels, n, err := index.LoadReferences(*refsPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "load references:", err)
		os.Exit(1)
	}

	raw, err := os.ReadFile(*testDataPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "read testdata:", err)
		os.Exit(1)
	}
	var td testData
	if err := json.Unmarshal(raw, &td); err != nil {
		fmt.Fprintln(os.Stderr, "parse testdata:", err)
		os.Exit(1)
	}
	fmt.Printf("test-data.json references_checksum_sha256 = %s\n", td.ReferencesChecksum)
	fmt.Printf("test-data.json entries = %d, our references n = %d\n", len(td.Entries), n)

	rng := rand.New(rand.NewSource(1))
	idxs := rng.Perm(len(td.Entries))
	if *sampleN > len(idxs) {
		*sampleN = len(idxs)
	}
	idxs = idxs[:*sampleN]
	total := len(idxs)

	queries := make([][index.Dims]float32, total)
	for i, ti := range idxs {
		queries[i] = vectorize.Vectorize(&td.Entries[ti].Request)
	}

	fmt.Printf("computing exact brute-force ground truth for %d queries over %d references (parallel)...\n", total, n)
	bfResults := make([]int, total)
	start := time.Now()
	// Capped well below runtime.NumCPU(): this machine has shown
	// WHEA_UNCORRECTABLE_ERROR crashes under sustained all-core load.
	workers := runtime.NumCPU()
	if workers > 4 {
		workers = 4
	}
	var wg sync.WaitGroup
	chunk := (total + workers - 1) / workers
	for w := 0; w < workers; w++ {
		s := w * chunk
		e := s + chunk
		if s >= total {
			continue
		}
		if e > total {
			e = total
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			for i := s; i < e; i++ {
				bfResults[i] = bruteForce(vectors, labels, n, queries[i])
			}
		}(s, e)
	}
	wg.Wait()
	fmt.Printf("brute-force done in %s (%s/query)\n", time.Since(start).Round(time.Millisecond), time.Since(start)/time.Duration(total))

	for _, nProbe := range []int{8, 16, 24, 32, 48, 64, idx.K} {
		var agreeBFvsIVF, agreeExpVsBF, agreeExpVsIVF int
		var scoreDiffSum float64
		start := time.Now()
		for i, ti := range idxs {
			e := td.Entries[ti]
			bf := bfResults[i]
			ivf := idx.Search(queries[i], nProbe)

			bfApproved := float64(bf)/5.0 < 0.6
			ivfApproved := float64(ivf)/5.0 < 0.6

			if bf == ivf {
				agreeBFvsIVF++
			}
			if bfApproved == e.ExpectedApproved {
				agreeExpVsBF++
			}
			if ivfApproved == e.ExpectedApproved {
				agreeExpVsIVF++
			}
			scoreDiffSum += abs(float64(ivf)/5.0 - float64(bf)/5.0)
		}
		elapsed := time.Since(start)
		fmt.Printf(
			"nProbe=%-5d bf-vs-ivf agree=%.2f%%  expected-vs-bf=%.2f%%  expected-vs-ivf=%.2f%%  avgScoreDiff=%.4f  ivf-time/query=%s\n",
			nProbe,
			100*float64(agreeBFvsIVF)/float64(total),
			100*float64(agreeExpVsBF)/float64(total),
			100*float64(agreeExpVsIVF)/float64(total),
			scoreDiffSum/float64(total),
			(elapsed / time.Duration(total)),
		)
	}
}

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
