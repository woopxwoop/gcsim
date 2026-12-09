package optimization

import (
	"math"
	"testing"

	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/optimization/optstats"
)

func rolls(m map[attributes.Stat]int) []int {
	out := make([]int, attributes.EndStatType)
	for s, n := range m {
		out[s] = n
	}
	return out
}

func sumLiquid(a []int) int {
	n := 0
	for _, s := range allLiquidSubstats {
		n += a[s]
	}
	return n
}

func TestHalfwayAllocation(t *testing.T) {
	for _, tc := range []struct {
		name           string
		before, target []int
	}{
		{
			name:   "even move",
			before: rolls(map[attributes.Stat]int{attributes.CR: 10, attributes.CD: 10}),
			target: rolls(map[attributes.Stat]int{attributes.CR: 6, attributes.CD: 10, attributes.EM: 4}),
		},
		{
			name:   "odd moves round and still spend the budget",
			before: rolls(map[attributes.Stat]int{attributes.HPP: 1, attributes.CD: 19}),
			target: rolls(map[attributes.Stat]int{attributes.HPP: 16, attributes.EM: 4}),
		},
		{
			name:   "from empty (round 1 shape)",
			before: rolls(nil),
			target: rolls(map[attributes.Stat]int{attributes.CR: 9, attributes.CD: 11}),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := halfwayAllocation([][]int{tc.before}, [][]int{tc.target})[0]
			if sumLiquid(got) != sumLiquid(tc.target) {
				t.Errorf("total rolls %d, want %d (budget must stay spent)", sumLiquid(got), sumLiquid(tc.target))
			}
			for _, s := range allLiquidSubstats {
				lo, hi := min(tc.before[s], tc.target[s]), max(tc.before[s], tc.target[s])
				if got[s] < lo || got[s] > hi {
					t.Errorf("%v = %d, outside [%d, %d] between before and target", attributes.StatTypeString[s], got[s], lo, hi)
				}
			}
		})
	}
}

func TestHiddenTermOnlyCountsProbedStats(t *testing.T) {
	var hidden [attributes.EndStatType]float64
	hidden[attributes.HPP] = 278
	hidden[attributes.EM] = -29
	hidden[attributes.CD] = 999 // never probed: must be ignored
	recorded := rolls(map[attributes.Stat]int{attributes.EM: 20})
	alloc := rolls(map[attributes.Stat]int{attributes.EM: 12, attributes.HPP: 6, attributes.CD: 2})
	want := 278.0*6 + -29.0*-8
	if got := hiddenTerm(&hidden, alloc, recorded); got != want {
		t.Errorf("hiddenTerm = %v, want %v", got, want)
	}
}

// A flat roll's hidden value is the percent roll's, scaled by how much total stat each
// adds: flat value vs base*percent value.
func TestDeriveFlatHidden(t *testing.T) {
	stats := &SubstatOptimizerDetails{substatValues: make([]float64, attributes.EndStatType)}
	stats.substatValues[attributes.ATKP] = 0.0496
	stats.substatValues[attributes.ATK] = 16.54
	stats.substatValues[attributes.HPP] = 0.0496
	stats.substatValues[attributes.HP] = 253.94

	var h [attributes.EndStatType]float64
	h[attributes.ATKP] = 202
	h[attributes.HPP] = 278
	stats.deriveFlatHidden(&h, optstats.BaseStats{ATK: 900, HP: 14000, DEF: 800}, 0)

	if want := 202 * 16.54 / (900 * 0.0496); math.Abs(h[attributes.ATK]-want) > 1e-9 {
		t.Errorf("flat ATK hidden = %v, want %v", h[attributes.ATK], want)
	}
	if want := 278 * 253.94 / (14000 * 0.0496); math.Abs(h[attributes.HP]-want) > 1e-9 {
		t.Errorf("flat HP hidden = %v, want %v", h[attributes.HP], want)
	}
	if h[attributes.DEF] != 0 {
		t.Errorf("flat DEF hidden = %v, want 0 (DEF%% hidden is 0)", h[attributes.DEF])
	}
	// The correction term must count flat rolls.
	alloc := rolls(map[attributes.Stat]int{attributes.ATK: 4})
	if got, want := hiddenTerm(&h, alloc, rolls(nil)), 4*h[attributes.ATK]; got != want {
		t.Errorf("hiddenTerm with 4 flat ATK = %v, want %v", got, want)
	}
}
