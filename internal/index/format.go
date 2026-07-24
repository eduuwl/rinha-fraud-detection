// Package index implements an IVF (inverted-file) approximate nearest
// neighbor index over int8-quantized 14-dim vectors, built offline from
// references.json.gz and loaded read-only at API startup.
package index

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"unsafe"
)

const (
	Dims = 14
	// QuantScale maps the clamped [-1,1] float32 range onto int16, giving
	// ~258x finer resolution than int8 (validated to cut brute-force
	// disagreement from ~7% to well under 1%, at negligible memory cost
	// given the 350MB budget).
	QuantScale = 32767.0
	magic      = uint32(0x52495633) // "RIV3"
)

// Header is the fixed-size binary index header.
type Header struct {
	Magic uint32
	N     int32 // total vectors
	K     int32 // number of clusters
	D     int32 // dimensions (14)
}

const headerSize = 16 // 4 uint32/int32 fields

func writeHeader(w io.Writer, h Header) error {
	var buf [headerSize]byte
	binary.LittleEndian.PutUint32(buf[0:4], h.Magic)
	binary.LittleEndian.PutUint32(buf[4:8], uint32(h.N))
	binary.LittleEndian.PutUint32(buf[8:12], uint32(h.K))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(h.D))
	_, err := w.Write(buf[:])
	return err
}

func readHeader(r io.Reader) (Header, error) {
	var buf [headerSize]byte
	if _, err := io.ReadFull(r, buf[:]); err != nil {
		return Header{}, err
	}
	h := Header{
		Magic: binary.LittleEndian.Uint32(buf[0:4]),
		N:     int32(binary.LittleEndian.Uint32(buf[4:8])),
		K:     int32(binary.LittleEndian.Uint32(buf[8:12])),
		D:     int32(binary.LittleEndian.Uint32(buf[12:16])),
	}
	if h.Magic != magic {
		return h, fmt.Errorf("index: bad magic %x", h.Magic)
	}
	return h, nil
}

// float32SliceToBytes reinterprets a []float32 as its little-endian byte
// representation without copying (safe on little-endian amd64/arm64 hosts,
// which is the only target platform for this project).
func float32SliceToBytes(f []float32) []byte {
	if len(f) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
}

func bytesToFloat32Slice(b []byte) []float32 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
}

func int32SliceToBytes(v []int32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

func bytesToInt32Slice(b []byte) []int32 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*int32)(unsafe.Pointer(&b[0])), len(b)/4)
}

func int16SliceToBytes(v []int16) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*2)
}

func bytesToInt16Slice(b []byte) []int16 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*int16)(unsafe.Pointer(&b[0])), len(b)/2)
}

// Write serializes the full index to path.
func Write(path string, centroids []float32, offsets []int32, vectors []int16, labels []uint8, n, k int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriterSize(f, 4<<20)

	h := Header{Magic: magic, N: int32(n), K: int32(k), D: int32(Dims)}
	if err := writeHeader(w, h); err != nil {
		return err
	}
	if _, err := w.Write(float32SliceToBytes(centroids)); err != nil {
		return err
	}
	if _, err := w.Write(int32SliceToBytes(offsets)); err != nil {
		return err
	}
	if _, err := w.Write(int16SliceToBytes(vectors)); err != nil {
		return err
	}
	if _, err := w.Write(labels); err != nil {
		return err
	}
	return w.Flush()
}

// Index is the read-only in-memory representation loaded at startup.
type Index struct {
	N, K int
	// Centroids is K*Dims float32, row-major.
	Centroids []float32
	// Offsets has K+1 entries: cluster c owns Vectors[Offsets[c]:Offsets[c+1]].
	Offsets []int32
	// Vectors is N*Dims int16, row-major, reordered by cluster.
	Vectors []int16
	// Labels is N bytes (0=legit, 1=fraud), aligned with Vectors ordering.
	Labels []uint8
}

// Load reads the full index file into memory.
func Load(path string) (*Index, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) < headerSize {
		return nil, fmt.Errorf("index: file too small")
	}
	h, err := readHeader(bufioReaderOf(raw[:headerSize]))
	if err != nil {
		return nil, err
	}
	off := headerSize
	centroidsLen := int(h.K) * Dims * 4
	centroids := bytesToFloat32Slice(raw[off : off+centroidsLen])
	off += centroidsLen

	offsetsLen := (int(h.K) + 1) * 4
	offsets := bytesToInt32Slice(raw[off : off+offsetsLen])
	off += offsetsLen

	vectorsLen := int(h.N) * Dims * 2
	vectors := bytesToInt16Slice(raw[off : off+vectorsLen])
	off += vectorsLen

	labelsLen := int(h.N)
	labels := raw[off : off+labelsLen]

	return &Index{
		N:         int(h.N),
		K:         int(h.K),
		Centroids: centroids,
		Offsets:   offsets,
		Vectors:   vectors,
		Labels:    labels,
	}, nil
}

func bufioReaderOf(b []byte) io.Reader {
	return &sliceReader{b: b}
}

type sliceReader struct {
	b []byte
}

func (s *sliceReader) Read(p []byte) (int, error) {
	n := copy(p, s.b)
	s.b = s.b[n:]
	if n == 0 {
		return 0, io.EOF
	}
	return n, nil
}

// Quantize maps a clamped-to-[-1,1] float32 value to its int16 representation.
func Quantize(x float32) int16 {
	if x > 1 {
		x = 1
	} else if x < -1 {
		x = -1
	}
	return int16(math.Round(float64(x) * QuantScale))
}
