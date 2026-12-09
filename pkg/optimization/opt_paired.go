package optimization

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/optimization/optstats"
)

// Sequential paired estimate of the expected-DPS change from moving one liquid roll.
//
// Both sides of a batch run from the same seed, so iteration i of the baseline and of the
// moved allocation see the same RNG stream; their per-seed difference cancels most of the
// rotation noise. Batches keep coming while the decision is still close (the mean is within
// pairedZ standard errors of the threshold), so clear-cut swaps stay cheap and only marginal
// ones pay for more iterations.
const (
	pairedBatchIter = 100
	pairedMinIter   = 200
	pairedMaxIter   = 600
	pairedZ         = 2.0
	// pairedIndifference is the fraction of team DPS below which a gain is treated as zero:
	// once the confidence interval is narrower than this, more sampling can't change a
	// decision that matters, so near-zero swaps stop at pairedMinIter instead of the cap.
	pairedIndifference = 0.0005
)

type pairedEstimate struct {
	mean, se float64
	n        int
}

// above reports whether the estimate clears threshold by more than z standard errors.
// z = 0 accepts on the mean alone; larger z keeps the current allocation unless the gain
// is clearly real, which stops near-zero swaps from random-walking between runs.
func (e pairedEstimate) above(threshold, z float64) bool {
	return e.mean-z*e.se > threshold
}

func (e pairedEstimate) String() string {
	return fmt.Sprintf("%+.0f ± %.0f (n=%d)", e.mean, e.se, e.n)
}

func newPairedEstimate(diffs []float64) pairedEstimate {
	n := len(diffs)
	m := mean(diffs)
	if n < 2 {
		return pairedEstimate{mean: m, se: math.Inf(1), n: n}
	}
	ss := 0.0
	for _, d := range diffs {
		ss += (d - m) * (d - m)
	}
	return pairedEstimate{mean: m, se: math.Sqrt(ss / float64(n-1) / float64(n)), n: n}
}

// expectedDpsBySeed runs the current allocation and returns total expected DPS per sim seed.
func (stats *SubstatOptimizerDetails) expectedDpsBySeed(seed int64) map[int64]float64 {
	stats.simcfg.Characters = stats.charProfilesCopy
	a := optstats.NewDamageAggBuffer(stats.simcfg)
	_, err := optstats.RunWithConfigCustomStats(context.TODO(), stats.cfg, stats.file, stats.simcfg, stats.gcsl, stats.simopt, seed, optstats.OptimizerDmgStat, a.Add)
	if err != nil {
		stats.optimizer.logger.Fatal(err.Error())
	}
	return a.BySeed
}

// liquidMove moves one liquid roll between substats of one character.
type liquidMove struct{ from, to attributes.Stat }

func (stats *SubstatOptimizerDetails) applyMoves(idxChar int, moves []liquidMove) {
	for _, m := range moves {
		stats.moveLiquid(idxChar, m.from, m.to, 1)
	}
}

func (stats *SubstatOptimizerDetails) revertMoves(idxChar int, moves []liquidMove) {
	for i := len(moves) - 1; i >= 0; i-- {
		stats.moveLiquid(idxChar, moves[i].to, moves[i].from, 1)
	}
}

// pairedBatch is one batch of pairedBatchIter sims of an allocation: expected DPS per sim seed.
type pairedBatch struct {
	seed int64
	dps  map[int64]float64
}

// pairedMoveGain estimates DPS(after moves) - DPS(now) with real burst energy, sampling until
// the sign relative to threshold is resolved or pairedMaxIter is hit. The allocation is left
// unchanged.
//
// base caches batches already run for the current allocation; they are reused first and any
// new baseline batch is appended. The returned batches are the moved allocation's runs at the
// same seeds, so after applying moves the caller can pass them as the next step's base and
// skip re-running the baseline.
func (stats *SubstatOptimizerDetails) pairedMoveGain(idxChar int, moves []liquidMove, threshold float64, base *[]pairedBatch) (pairedEstimate, []pairedBatch) {
	origIter := stats.simcfg.Settings.Iterations
	origIgnore := stats.simcfg.Settings.IgnoreBurstEnergy
	defer func() {
		stats.simcfg.Settings.Iterations = origIter
		stats.simcfg.Settings.IgnoreBurstEnergy = origIgnore
	}()
	stats.simcfg.Settings.Iterations = pairedBatchIter
	stats.simcfg.Settings.IgnoreBurstEnergy = false

	var (
		diffs   []float64
		moved   []pairedBatch
		baseSum float64
	)
	est := pairedEstimate{se: math.Inf(1)}
	for k := 0; len(diffs) < pairedMaxIter; k++ {
		if k == len(*base) {
			seed := time.Now().UnixNano()
			*base = append(*base, pairedBatch{seed: seed, dps: stats.expectedDpsBySeed(seed)})
		}
		b := (*base)[k]
		stats.applyMoves(idxChar, moves)
		m := pairedBatch{seed: b.seed, dps: stats.expectedDpsBySeed(b.seed)}
		stats.revertMoves(idxChar, moves)
		moved = append(moved, m)
		for s, bd := range b.dps {
			if md, ok := m.dps[s]; ok {
				diffs = append(diffs, md-bd)
				baseSum += bd
			}
		}
		est = newPairedEstimate(diffs)
		if est.n < pairedMinIter {
			continue
		}
		halfWidth := pairedZ * est.se
		if math.Abs(est.mean-threshold) > halfWidth || halfWidth < pairedIndifference*baseSum/float64(est.n) {
			break
		}
	}
	return est, moved
}

// erAddMoves returns the swaps for adding rolls ER rolls, taking donors in order of increasing
// DPS cost (donors[0] is the cheapest) and never draining a donor below zero. It returns nil
// when that many rolls can't be moved within ER's limit.
func (stats *SubstatOptimizerDetails) erAddMoves(idxChar int, donors []attributes.Stat, rolls int) []liquidMove {
	if stats.charSubstatFinal[idxChar][attributes.ER]+rolls > stats.charSubstatLimits[idxChar][attributes.ER] {
		return nil
	}
	var moves []liquidMove
	for _, d := range donors {
		for range stats.charSubstatFinal[idxChar][d] {
			if len(moves) == rolls {
				return moves
			}
			moves = append(moves, liquidMove{from: d, to: attributes.ER})
		}
	}
	if len(moves) == rolls {
		return moves
	}
	return nil
}
