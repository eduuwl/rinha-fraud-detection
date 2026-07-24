// Package vectorize turns a /fraud-score payload into the 14-dimension
// vector described in REGRAS_DE_DETECCAO.md.
package vectorize

import (
	"time"

	"rinha2026/internal/model"
)

const Dims = 14

func clamp01(x float64) float64 {
	if x < 0 {
		return 0
	}
	if x > 1 {
		return 1
	}
	return x
}

// Vectorize converts a request payload into the 14-dim normalized vector.
// Dimensions 5 and 6 are set to -1 (sentinel) when LastTransaction is nil.
func Vectorize(r *model.Request) [Dims]float32 {
	var v [Dims]float32

	requestedAt, _ := time.Parse(time.RFC3339, r.Transaction.RequestedAt)
	requestedAt = requestedAt.UTC()

	// 0: amount
	v[0] = float32(clamp01(r.Transaction.Amount / norm.MaxAmount))

	// 1: installments
	v[1] = float32(clamp01(float64(r.Transaction.Installments) / norm.MaxInstallments))

	// 2: amount_vs_avg
	amountVsAvg := 0.0
	if r.Customer.AvgAmount > 0 {
		amountVsAvg = (r.Transaction.Amount / r.Customer.AvgAmount) / norm.AmountVsAvgRatio
	} else if r.Transaction.Amount > 0 {
		amountVsAvg = 1.0
	}
	v[2] = float32(clamp01(amountVsAvg))

	// 3: hour_of_day (UTC, 0-23)
	v[3] = float32(float64(requestedAt.Hour()) / 23.0)

	// 4: day_of_week (Mon=0 .. Sun=6)
	wd := int(requestedAt.Weekday())
	dayOfWeek := (wd + 6) % 7
	v[4] = float32(float64(dayOfWeek) / 6.0)

	// 5 & 6: depend on last_transaction
	if r.LastTransaction == nil {
		v[5] = -1
		v[6] = -1
	} else {
		lastAt, _ := time.Parse(time.RFC3339, r.LastTransaction.Timestamp)
		minutesSince := requestedAt.Sub(lastAt.UTC()).Minutes()
		v[5] = float32(clamp01(minutesSince / norm.MaxMinutes))
		v[6] = float32(clamp01(r.LastTransaction.KmFromCurrent / norm.MaxKm))
	}

	// 7: km_from_home
	v[7] = float32(clamp01(r.Terminal.KmFromHome / norm.MaxKm))

	// 8: tx_count_24h
	v[8] = float32(clamp01(float64(r.Customer.TxCount24h) / norm.MaxTxCount24h))

	// 9: is_online
	if r.Terminal.IsOnline {
		v[9] = 1
	}

	// 10: card_present
	if r.Terminal.CardPresent {
		v[10] = 1
	}

	// 11: unknown_merchant (1 = unknown)
	known := false
	for _, m := range r.Customer.KnownMerchants {
		if m == r.Merchant.ID {
			known = true
			break
		}
	}
	if !known {
		v[11] = 1
	}

	// 12: mcc_risk
	v[12] = float32(MCCRisk(r.Merchant.MCC))

	// 13: merchant_avg_amount
	v[13] = float32(clamp01(r.Merchant.AvgAmount / norm.MaxMerchantAvgAmount))

	return v
}
