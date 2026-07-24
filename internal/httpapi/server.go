// Package httpapi exposes the two required endpoints: GET /ready and
// POST /fraud-score.
package httpapi

import (
	"encoding/json"
	"log"
	"net/http"

	"rinha2026/internal/index"
	"rinha2026/internal/model"
	"rinha2026/internal/vectorize"
)

type Server struct {
	idx    *index.Index
	nProbe int
}

func New(idx *index.Index, nProbe int) *Server {
	return &Server{idx: idx, nProbe: nProbe}
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ready", s.handleReady)
	mux.HandleFunc("POST /fraud-score", s.handleFraudScore)
	return mux
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	w.WriteHeader(http.StatusOK)
}

func (s *Server) handleFraudScore(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()

	var req model.Request
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		// Malformed payload should never happen against the official test
		// data; degrade to a fast, well-formed 200 instead of an HTTP
		// error, since HTTP errors are weighted far worse than a
		// misclassification in the scoring formula.
		log.Printf("fraud-score: bad payload: %v", err)
		writeJSON(w, model.Response{Approved: true, FraudScore: 0})
		return
	}

	vec := vectorize.Vectorize(&req)
	fraudVotes := s.idx.Search(vec, s.nProbe)
	score := float64(fraudVotes) / float64(index.KNN)

	writeJSON(w, model.Response{
		Approved:   score < 0.6,
		FraudScore: score,
	})
}

func writeJSON(w http.ResponseWriter, resp model.Response) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}
