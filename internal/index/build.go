package index

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sync"
	"time"
)

// LoadReferences streams references.json.gz and returns flat float32
// vectors (n*Dims) and their labels (0=legit, 1=fraud).
func LoadReferences(path string) (vectors []float32, labels []uint8, n int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, 0, err
	}
	defer f.Close()

	gz, err := gzip.NewReader(bufio.NewReaderSize(f, 4<<20))
	if err != nil {
		return nil, nil, 0, err
	}
	defer gz.Close()

	dec := json.NewDecoder(bufio.NewReaderSize(gz, 4<<20))
	if _, err := dec.Token(); err != nil { // consume '['
		return nil, nil, 0, fmt.Errorf("index: reading opening token: %w", err)
	}

	const initialCap = 3_100_000
	vectors = make([]float32, 0, initialCap*Dims)
	labels = make([]uint8, 0, initialCap)

	type refEntry struct {
		Vector []float64 `json:"vector"`
		Label  string    `json:"label"`
	}
	var e refEntry
	start := time.Now()
	for dec.More() {
		e.Vector = e.Vector[:0]
		if err := dec.Decode(&e); err != nil {
			return nil, nil, 0, fmt.Errorf("index: decoding entry %d: %w", n, err)
		}
		if len(e.Vector) != Dims {
			return nil, nil, 0, fmt.Errorf("index: entry %d has %d dims, want %d", n, len(e.Vector), Dims)
		}
		for _, v := range e.Vector {
			vectors = append(vectors, float32(v))
		}
		lbl := uint8(0)
		if e.Label == "fraud" {
			lbl = 1
		}
		labels = append(labels, lbl)
		n++
		if n%500_000 == 0 {
			fmt.Fprintf(os.Stderr, "index: loaded %d references (%s elapsed)\n", n, time.Since(start).Round(time.Second))
		}
	}
	fmt.Fprintf(os.Stderr, "index: loaded %d references total (%s elapsed)\n", n, time.Since(start).Round(time.Second))
	return vectors, labels, n, nil
}

// BuildParams configures the IVF training.
type BuildParams struct {
	K          int
	Iterations int
	SampleSize int
	Seed       int64
}

func distSq(a []float32, aOff int, b []float32, bOff int) float32 {
	var d float32
	for j := 0; j < Dims; j++ {
		diff := a[aOff+j] - b[bOff+j]
		d += diff * diff
	}
	return d
}

// maxBuildWorkers caps parallelism during offline preprocessing. This
// machine has shown WHEA_UNCORRECTABLE_ERROR crashes under sustained
// all-core load, so we deliberately leave cores idle instead of using
// runtime.NumCPU() directly.
const maxBuildWorkers = 4

func buildWorkers() int {
	w := runtime.NumCPU()
	if w > maxBuildWorkers {
		w = maxBuildWorkers
	}
	if w < 1 {
		w = 1
	}
	return w
}

func parallelFor(n int, fn func(start, end int)) {
	workers := buildWorkers()
	if workers > n {
		workers = n
	}
	if workers <= 1 {
		fn(0, n)
		return
	}
	chunk := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start := w * chunk
		end := start + chunk
		if start >= n {
			break
		}
		if end > n {
			end = n
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			fn(s, e)
		}(start, end)
	}
	wg.Wait()
}

func assignNearest(vectors []float32, start, end int, centroids []float32, k int, out []int32) {
	for i := start; i < end; i++ {
		off := i * Dims
		best := 0
		bestD := distSq(vectors, off, centroids, 0)
		for c := 1; c < k; c++ {
			d := distSq(vectors, off, centroids, c*Dims)
			if d < bestD {
				bestD = d
				best = c
			}
		}
		out[i] = int32(best)
	}
}

// trainCentroids runs Lloyd's algorithm on a random sample of the dataset.
func trainCentroids(vectors []float32, n int, p BuildParams) []float32 {
	rng := rand.New(rand.NewSource(p.Seed))
	sampleSize := p.SampleSize
	if sampleSize > n {
		sampleSize = n
	}
	sampleIdx := rng.Perm(n)[:sampleSize]
	sample := make([]float32, sampleSize*Dims)
	for i, idx := range sampleIdx {
		copy(sample[i*Dims:(i+1)*Dims], vectors[idx*Dims:(idx+1)*Dims])
	}

	// init: distinct random sample points as initial centroids
	initOrder := rng.Perm(sampleSize)[:p.K]
	centroids := make([]float32, p.K*Dims)
	for c, idx := range initOrder {
		copy(centroids[c*Dims:(c+1)*Dims], sample[idx*Dims:(idx+1)*Dims])
	}

	assign := make([]int32, sampleSize)
	workers := buildWorkers()

	for iter := 0; iter < p.Iterations; iter++ {
		parallelFor(sampleSize, func(s, e int) {
			assignNearest(sample, s, e, centroids, p.K, assign)
		})

		sums := make([][]float64, workers)
		counts := make([][]int32, workers)
		for w := range sums {
			sums[w] = make([]float64, p.K*Dims)
			counts[w] = make([]int32, p.K)
		}
		chunk := (sampleSize + workers - 1) / workers
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			s := w * chunk
			e := s + chunk
			if s >= sampleSize {
				continue
			}
			if e > sampleSize {
				e = sampleSize
			}
			wg.Add(1)
			go func(w, s, e int) {
				defer wg.Done()
				for i := s; i < e; i++ {
					c := assign[i]
					counts[w][c]++
					base := i * Dims
					cbase := int(c) * Dims
					for j := 0; j < Dims; j++ {
						sums[w][cbase+j] += float64(sample[base+j])
					}
				}
			}(w, s, e)
		}
		wg.Wait()

		totalSum := make([]float64, p.K*Dims)
		totalCount := make([]int32, p.K)
		for w := 0; w < workers; w++ {
			for i, v := range sums[w] {
				totalSum[i] += v
			}
			for i, v := range counts[w] {
				totalCount[i] += v
			}
		}
		for c := 0; c < p.K; c++ {
			if totalCount[c] == 0 {
				// re-seed empty cluster to a random sample point
				idx := rng.Intn(sampleSize)
				copy(centroids[c*Dims:(c+1)*Dims], sample[idx*Dims:(idx+1)*Dims])
				continue
			}
			base := c * Dims
			for j := 0; j < Dims; j++ {
				centroids[base+j] = float32(totalSum[base+j] / float64(totalCount[c]))
			}
		}
		fmt.Fprintf(os.Stderr, "index: kmeans iteration %d/%d done\n", iter+1, p.Iterations)
	}
	return centroids
}

// Build runs the full IVF training + assignment + quantization pipeline,
// returning the pieces ready to be passed to Write.
func Build(vectors []float32, labels []uint8, n int, p BuildParams) (centroids []float32, offsets []int32, qVectors []int16, rLabels []uint8) {
	centroids = trainCentroids(vectors, n, p)

	clusterID := make([]int32, n)
	fmt.Fprintln(os.Stderr, "index: assigning all vectors to nearest centroid...")
	start := time.Now()
	parallelFor(n, func(s, e int) {
		assignNearest(vectors, s, e, centroids, p.K, clusterID)
	})
	fmt.Fprintf(os.Stderr, "index: full assignment done in %s\n", time.Since(start).Round(time.Second))

	counts := make([]int32, p.K)
	for i := 0; i < n; i++ {
		counts[clusterID[i]]++
	}
	offsets = make([]int32, p.K+1)
	for c := 0; c < p.K; c++ {
		offsets[c+1] = offsets[c] + counts[c]
	}

	cursor := make([]int32, p.K)
	copy(cursor, offsets[:p.K])

	qVectors = make([]int16, n*Dims)
	rLabels = make([]uint8, n)
	for i := 0; i < n; i++ {
		c := clusterID[i]
		pos := cursor[c]
		cursor[c]++
		srcOff := i * Dims
		dstOff := int(pos) * Dims
		for j := 0; j < Dims; j++ {
			qVectors[dstOff+j] = Quantize(vectors[srcOff+j])
		}
		rLabels[pos] = labels[i]
	}

	return centroids, offsets, qVectors, rLabels
}

