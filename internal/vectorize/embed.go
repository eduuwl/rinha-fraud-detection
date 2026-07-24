package vectorize

import (
	_ "embed"
	"encoding/json"
)

//go:embed data/normalization.json
var normalizationJSON []byte

//go:embed data/mcc_risk.json
var mccRiskJSON []byte

// Normalization holds the constants from normalization.json.
type Normalization struct {
	MaxAmount             float64 `json:"max_amount"`
	MaxInstallments       float64 `json:"max_installments"`
	AmountVsAvgRatio      float64 `json:"amount_vs_avg_ratio"`
	MaxMinutes            float64 `json:"max_minutes"`
	MaxKm                 float64 `json:"max_km"`
	MaxTxCount24h         float64 `json:"max_tx_count_24h"`
	MaxMerchantAvgAmount  float64 `json:"max_merchant_avg_amount"`
}

const defaultMCCRisk = 0.5

var (
	norm    Normalization
	mccRisk map[string]float64
)

func init() {
	if err := json.Unmarshal(normalizationJSON, &norm); err != nil {
		panic("vectorize: failed to parse embedded normalization.json: " + err.Error())
	}
	if err := json.Unmarshal(mccRiskJSON, &mccRisk); err != nil {
		panic("vectorize: failed to parse embedded mcc_risk.json: " + err.Error())
	}
}

// MCCRisk returns the risk score for a MCC, defaulting to 0.5 when unknown.
func MCCRisk(mcc string) float64 {
	if v, ok := mccRisk[mcc]; ok {
		return v
	}
	return defaultMCCRisk
}
