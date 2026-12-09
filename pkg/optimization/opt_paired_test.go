package optimization

import (
	"math"
	"testing"

	"github.com/genshinsim/gcsim/pkg/core/attributes"
)

func TestNewPairedEstimate(t *testing.T) {
	e := newPairedEstimate([]float64{1, 2, 3, 4})
	if e.mean != 2.5 || e.n != 4 {
		t.Fatalf("mean/n = %v/%v, want 2.5/4", e.mean, e.n)
	}
	// sample sd = sqrt(5/3), se = sd/2
	if want := math.Sqrt(5.0/3.0) / 2; math.Abs(e.se-want) > 1e-12 {
		t.Fatalf("se = %v, want %v", e.se, want)
	}
	if !math.IsInf(newPairedEstimate([]float64{7}).se, 1) {
		t.Fatal("single sample should have infinite se")
	}
}

func TestPairedEstimateAbove(t *testing.T) {
	e := pairedEstimate{mean: 50, se: 30, n: 200}
	if !e.above(0, 0) {
		t.Error("z=0: positive mean should clear 0")
	}
	if e.above(0, 2) {
		t.Error("z=2: mean within 2 se of 0 should not clear it")
	}
	if !(pairedEstimate{mean: 70, se: 30}).above(0, 2) {
		t.Error("z=2: mean beyond 2 se should clear 0")
	}
}

func TestErAddMoves(t *testing.T) {
	final := make([]int, attributes.EndStatType)
	limits := make([]int, attributes.EndStatType)
	final[attributes.CD] = 1
	final[attributes.CR] = 5
	final[attributes.ER] = 2
	limits[attributes.ER] = 4
	stats := &SubstatOptimizerDetails{charSubstatFinal: [][]int{final}, charSubstatLimits: [][]int{limits}}
	donors := []attributes.Stat{attributes.CD, attributes.CR}

	// Cheapest donor first, spilling to the next once it is empty.
	got := stats.erAddMoves(0, donors, 2)
	want := []liquidMove{{attributes.CD, attributes.ER}, {attributes.CR, attributes.ER}}
	if len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
		t.Fatalf("erAddMoves(2) = %v, want %v", got, want)
	}
	// ER limit 4 with 2 held: a third roll does not fit.
	if got := stats.erAddMoves(0, donors, 3); got != nil {
		t.Fatalf("erAddMoves over ER limit = %v, want nil", got)
	}
	// Not enough donor rolls.
	limits[attributes.ER] = 10
	if got := stats.erAddMoves(0, donors, 7); got != nil {
		t.Fatalf("erAddMoves past donor supply = %v, want nil", got)
	}
}
