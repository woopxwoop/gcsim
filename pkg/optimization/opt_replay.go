package optimization

import (
	"context"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/optimization/optstats"
)

// Replay-based DMG substat optimizer (option replay=1), an alternative to the
// finite-difference prune in opt_damage.go.
//
// Each round records every hit once (optstats.OptimizerHitStat), searches allocations
// against the recorded hits in microseconds, then re-records at the proposal. The
// re-recording both validates the proposal with a real sim and refreshes the model for
// effects replay cannot see (conversions, cross-character buffs, rotation changes).
// Every round uses the same seed so consecutive rounds compare paired, not noisy.
//
// Gradient correction: replay is exact for the damage formula but blind to effects
// upstream of the snapshot (Nilou HP -> bloom bonus, Lauma/Nahida EM -> team buffs,
// conversions, rotation changes). From round 2 on, each round probes the stats buffs
// scale on with real same-seed sims and adds the measured gap (real - replay) as a
// linear term per roll. The corrected model then matches the real sim's value and
// slope at the current allocation, so the round loop converges on the real optimum.

const (
	replayIterations = 100
	replayMaxRounds  = 4
	// A proposal whose real DPS misses the prediction by more than this fraction
	// triggers another record-and-search round.
	replayStaleMiss = 0.005
	// Keep iterating while a round still gains at least this fraction of DPS.
	replayMinRoundGain = 0.002
	// Probes for the gradient correction: rolls added and sim iterations per probe.
	replayProbeRolls      = 2
	replayProbeIterations = 25
)

// replayProbeStats are the substats gcsim buffs and conversions scale on. CR/CD feed
// only the damage formula (measured hidden gradient exactly 0), so they are not probed.
// replayHiddenStats carry a correction: the probed stats plus the flat stats derived
// from them (see deriveFlatHidden).
var replayHiddenStats = []attributes.Stat{attributes.HPP, attributes.ATKP, attributes.DEFP, attributes.EM, attributes.HP, attributes.ATK, attributes.DEF}

var replayProbeStats = []attributes.Stat{attributes.HPP, attributes.ATKP, attributes.DEFP, attributes.EM}

func (stats *SubstatOptimizerDetails) optimizeNonERSubstatsReplay() []string {
	var opDebug []string
	origIter := stats.simcfg.Settings.Iterations
	stats.simcfg.Settings.IgnoreBurstEnergy = true
	stats.simcfg.Settings.Iterations = replayIterations
	stats.simcfg.Characters = stats.charProfilesCopy
	defer func() {
		stats.simcfg.Settings.IgnoreBurstEnergy = false
		stats.simcfg.Settings.Iterations = origIter
	}()

	stats.optimizer.logger.Info("Using hit-replay DMG optimizer...")
	charCount := len(stats.charProfilesCopy)
	for idxChar := range charCount {
		if stats.charWithFavonius[idxChar] {
			stats.charProfilesCopy[idxChar].Stats[attributes.CR] -= FavCritRateBias * stats.substatValues[attributes.CR] * stats.charSubstatRarityMod[idxChar]
		}
	}

	seed := time.Now().UnixNano()
	table := stats.recordHits(seed)
	charDps, frozenDps := table.Attribution()
	teamDps := table.TeamDps(table.NewDeltas())

	// Every character is searched by replay: what replay can't see (a support's buffs)
	// is measured by the probes below.
	for i := range charCount {
		share := 0.0
		if teamDps > 0 {
			share = charDps[i] / teamDps
		}
		frozen := 0.0
		if charDps[i] > 0 {
			frozen = frozenDps[i] / charDps[i]
		}
		opDebug = append(opDebug, fmt.Sprintf("%v: %.1f%% of team DPS, %d distinct hits, %.1f%% frozen",
			stats.charProfilesCopy[i].Base.Key, 100*share, table.Distinct(i), 100*frozen))
	}

	prevDps := teamDps
	// hidden[i][s]: team DPS per roll of s on character i that replay cannot see.
	// Round 1 searches on pure replay from an empty allocation, where probing would
	// measure an unrealistic point; later rounds probe at the current allocation.
	hidden := make([][attributes.EndStatType]float64, charCount)
	for round := range replayMaxRounds {
		if round > 0 {
			var probeLog []string
			hidden, probeLog = stats.measureHiddenGradients(seed)
			opDebug = append(opDebug, probeLog...)
		}
		// The table was recorded at this allocation; deltas are relative to it. Characters
		// are searched in turn, each seeing the others' already-chosen deltas, because
		// pooled reactions make one character's value depend on another's substats.
		before := stats.snapshotAllocation()
		deltas := table.NewDeltas()
		for i := range charCount {
			alloc := stats.searchAllocationReplay(table, i, before, deltas, &hidden[i])
			deltas[i] = stats.rollDelta(i, alloc, before[i])
			stats.applyAllocation(i, alloc)
		}
		predicted := stats.predictReplay(table, hidden, before)
		// Same allocation as last round: the model has nothing new to say. Skip the sim.
		if slices.EqualFunc(before, stats.charSubstatFinal, slices.Equal) {
			opDebug = append(opDebug, fmt.Sprintf("replay round %d: converged (no change)", round+1))
			break
		}

		next := stats.recordHits(seed)
		newDps := next.TeamDps(next.NewDeltas())
		opDebug = append(opDebug, fmt.Sprintf("replay round %d: prev=%.0f predicted=%.0f actual=%.0f",
			round+1, prevDps, predicted, newDps))

		accept, keepGoing := acceptReplayProposal(prevDps, predicted, newDps, round)
		// Trust region: a rejected step usually overshot a threshold the linear correction
		// can't see. Retry halfway before giving up.
		if !accept {
			proposal := stats.snapshotAllocation()
			half := halfwayAllocation(before, proposal)
			if !slices.EqualFunc(half, before, slices.Equal) && !slices.EqualFunc(half, proposal, slices.Equal) {
				stats.restoreAllocation(half)
				predicted = stats.predictReplay(table, hidden, before)
				next = stats.recordHits(seed)
				newDps = next.TeamDps(next.NewDeltas())
				opDebug = append(opDebug, fmt.Sprintf("replay round %d (half step): prev=%.0f predicted=%.0f actual=%.0f",
					round+1, prevDps, predicted, newDps))
				accept, keepGoing = acceptReplayProposal(prevDps, predicted, newDps, round)
			}
		}
		if !accept {
			stats.restoreAllocation(before)
			opDebug = append(opDebug, "replay: proposal rejected, keeping previous allocation")
			break
		}
		prevDps, table = newDps, next
		if !keepGoing {
			break
		}
	}

	if stats.optimizer.optionsMap["replay_diag"] > 0 {
		opDebug = append(opDebug, stats.diagnoseHiddenGradients(seed, table)...)
	}

	for i := range charCount {
		stats.charRelevantSubstats[i] = stats.finalizeRelevantSubstats(i)
		opDebug = append(opDebug, fmt.Sprintf("%v", stats.charProfilesCopy[i].Base.Key),
			PrettyPrintStatsCounts(stats.charSubstatFinal[i]))
	}
	return opDebug
}

// acceptReplayProposal decides what to do after a replay round.
//
//	prevDps   – real expected DPS of the allocation the round started from
//	predicted – what replay said the proposal would reach
//	newDps    – real expected DPS of the proposal (same seed as prevDps, so paired)
//	round     – 0-based round index (the loop also stops at replayMaxRounds)
//
// accept=false restores the previous allocation and stops.
// keepGoing=true re-runs the search on the fresh recording of the proposal.
//
// Rounds share a seed, so any drop is a real regression, not noise: reject it.
// Always run round 2, the first with the gradient correction. After that keep going
// while the model missed by more than replayStaleMiss (the correction measured at the
// old point no longer fits) or the round still gained replayMinRoundGain.
func acceptReplayProposal(prevDps, predicted, newDps float64, round int) (accept, keepGoing bool) {
	if newDps < prevDps {
		return false, false
	}
	miss := math.Abs(newDps-predicted) / max(newDps, 1)
	gain := (newDps - prevDps) / max(prevDps, 1)
	return true, round == 0 || miss > replayStaleMiss || gain > replayMinRoundGain
}

// recordHits runs one sim at the current allocation and returns its replay table.
func (stats *SubstatOptimizerDetails) recordHits(seed int64) *optstats.HitTable {
	stats.simcfg.Characters = stats.charProfilesCopy
	table := optstats.NewHitTable(len(stats.charProfilesCopy))
	_, err := optstats.RunWithConfigCustomStats(context.TODO(), stats.cfg, stats.file, stats.simcfg, stats.gcsl, stats.simopt, seed, optstats.OptimizerHitStat, table.Add)
	if err != nil {
		stats.optimizer.logger.Fatal(err.Error())
	}
	table.Flush()
	return table
}

// rollDelta converts a roll allocation into stat additions relative to the recorded one.
func (stats *SubstatOptimizerDetails) rollDelta(idxChar int, alloc, recorded []int) [attributes.EndStatType]float64 {
	var d [attributes.EndStatType]float64
	for _, s := range allLiquidSubstats {
		d[s] = float64(alloc[s]-recorded[s]) * stats.substatValues[s] * stats.charSubstatRarityMod[idxChar]
	}
	return d
}

// searchAllocationReplay finds the best non-ER roll allocation for one character under
// its liquid budget and per-substat caps: greedy fill, then 1:1 swaps until none helps.
// Replay is deterministic, so any positive gain is real under the model (no noise floor).
//
// recorded is the allocation the table was recorded at; deltas holds the other
// characters' current choices and is used as scratch for idxChar (restored on return).
//
// hidden is idxChar's measured per-roll gradient correction (zero before any probes).
func (stats *SubstatOptimizerDetails) searchAllocationReplay(table *optstats.HitTable, idxChar int, recorded [][]int, deltas optstats.Deltas, hidden *[attributes.EndStatType]float64) []int {
	limits := stats.charSubstatLimits[idxChar]
	alloc := make([]int, len(stats.charSubstatFinal[idxChar]))
	alloc[attributes.ER] = stats.charSubstatFinal[idxChar][attributes.ER]
	budget := stats.charTotalLiquidSubstats[idxChar] - alloc[attributes.ER]

	// Favonius procs are invisible to replay, so enforce the CR floor directly.
	if stats.charWithFavonius[idxChar] {
		alloc[attributes.CR] = min(max(FavCritRateAllocTarget-stats.fixedSubstatCount, 0), limits[attributes.CR], budget)
		budget -= alloc[attributes.CR]
	}

	saved := deltas[idxChar]
	defer func() { deltas[idxChar] = saved }()
	score := func() float64 {
		deltas[idxChar] = stats.rollDelta(idxChar, alloc, recorded[idxChar])
		return table.InvolvingDps(idxChar, deltas) + hiddenTerm(hidden, alloc, recorded[idxChar])
	}

	cur := score()
	for ; budget > 0; budget-- {
		best, bestStat := -1.0e300, attributes.NoStat
		for _, s := range allLiquidSubstats {
			if alloc[s] >= limits[s] {
				continue
			}
			alloc[s]++
			if v := score(); v > best {
				best, bestStat = v, s
			}
			alloc[s]--
		}
		if bestStat == attributes.NoStat {
			break // every substat capped; leftover handled by the ER/allstats step
		}
		alloc[bestStat]++
		cur = best
	}

	favFloor := 0
	if stats.charWithFavonius[idxChar] {
		favFloor = alloc[attributes.CR]
	}
	for range 200 { // bounded; each pass strictly improves the model value
		best, bestFrom, bestTo := cur, attributes.NoStat, attributes.NoStat
		for _, from := range allLiquidSubstats {
			if alloc[from] == 0 || (from == attributes.CR && alloc[from] <= favFloor) {
				continue
			}
			for _, to := range allLiquidSubstats {
				if to == from || alloc[to] >= limits[to] {
					continue
				}
				alloc[from]--
				alloc[to]++
				if v := score(); v > best {
					best, bestFrom, bestTo = v, from, to
				}
				alloc[to]--
				alloc[from]++
			}
		}
		if bestFrom == attributes.NoStat {
			break
		}
		alloc[bestFrom]--
		alloc[bestTo]++
		cur = best
	}
	return alloc
}

// applyAllocation sets a character's non-ER liquid rolls, keeping the profile in sync.
func (stats *SubstatOptimizerDetails) applyAllocation(idxChar int, alloc []int) {
	mod := stats.charSubstatRarityMod[idxChar]
	for _, s := range allLiquidSubstats {
		diff := alloc[s] - stats.charSubstatFinal[idxChar][s]
		stats.charSubstatFinal[idxChar][s] = alloc[s]
		stats.charProfilesCopy[idxChar].Stats[s] += float64(diff) * stats.substatValues[s] * mod
	}
}

func (stats *SubstatOptimizerDetails) snapshotAllocation() [][]int {
	out := make([][]int, len(stats.charSubstatFinal))
	for i := range out {
		out[i] = append([]int(nil), stats.charSubstatFinal[i]...)
	}
	return out
}

func (stats *SubstatOptimizerDetails) restoreAllocation(saved [][]int) {
	for i := range saved {
		stats.applyAllocation(i, saved[i])
	}
}

// predictReplay is the corrected model's team DPS for the current allocation, relative to
// the allocation the table and hidden gradients were measured at.
func (stats *SubstatOptimizerDetails) predictReplay(table *optstats.HitTable, hidden [][attributes.EndStatType]float64, recorded [][]int) float64 {
	deltas := table.NewDeltas()
	sum := 0.0
	for i := range deltas {
		deltas[i] = stats.rollDelta(i, stats.charSubstatFinal[i], recorded[i])
		sum += hiddenTerm(&hidden[i], stats.charSubstatFinal[i], recorded[i])
	}
	return table.TeamDps(deltas) + sum
}

// halfwayAllocation moves each character halfway from before toward target in whole
// rolls, keeping target's total roll count (so the liquid budget stays fully spent).
func halfwayAllocation(before, target [][]int) [][]int {
	out := make([][]int, len(target))
	for i := range target {
		h := slices.Clone(before[i])
		want, have := 0, 0
		for _, s := range allLiquidSubstats {
			h[s] = before[i][s] + (target[i][s]-before[i][s])/2
			want += target[i][s]
			have += h[s]
		}
		// Integer halving rounds toward before; settle the difference toward target.
		for _, s := range allLiquidSubstats {
			for have < want && h[s] < target[i][s] {
				h[s]++
				have++
			}
			for have > want && h[s] > target[i][s] {
				h[s]--
				have--
			}
		}
		out[i] = h
	}
	return out
}

// deriveFlatHidden fills the flat ATK/HP/DEF corrections from the percent ones. Buffs
// that scale on a character's total ATK (HP, DEF) see one flat roll as flat/(base*pct)
// of a percent roll, so the hidden value scales by that ratio. Buffs on base stats only
// measure 0 for the percent stat too, so they stay 0 here as they should.
func (stats *SubstatOptimizerDetails) deriveFlatHidden(h *[attributes.EndStatType]float64, base optstats.BaseStats, idxChar int) {
	for _, p := range []struct {
		pct, flat attributes.Stat
		base      float64
	}{
		{attributes.ATKP, attributes.ATK, base.ATK},
		{attributes.HPP, attributes.HP, base.HP},
		{attributes.DEFP, attributes.DEF, base.DEF},
	} {
		if p.base > 0 && stats.substatValues[p.pct] > 0 {
			h[p.flat] = h[p.pct] * stats.substatValues[p.flat] / (p.base * stats.substatValues[p.pct])
		}
	}
}

// hiddenTerm is the gradient correction for moving from the recorded allocation to alloc.
func hiddenTerm(hidden *[attributes.EndStatType]float64, alloc, recorded []int) float64 {
	sum := 0.0
	for _, s := range replayHiddenStats {
		sum += hidden[s] * float64(alloc[s]-recorded[s])
	}
	return sum
}

// probeStat adds rolls of s to character idxChar and returns the team DPS change replay
// predicts from base and the change a real same-seed sim measures. base must have been
// recorded with seed at the current allocation and iteration count.
func (stats *SubstatOptimizerDetails) probeStat(seed int64, base *optstats.HitTable, idxChar int, s attributes.Stat, rolls int) (pred, real float64) {
	add := float64(rolls) * stats.substatValues[s] * stats.charSubstatRarityMod[idxChar]
	zero := base.NewDeltas()
	baseDps := base.TeamDps(zero)
	deltas := base.NewDeltas()
	deltas[idxChar][s] = add
	pred = base.TeamDps(deltas) - baseDps

	stats.charProfilesCopy[idxChar].Stats[s] += add
	probe := stats.recordHits(seed)
	stats.charProfilesCopy[idxChar].Stats[s] -= add
	return pred, probe.TeamDps(probe.NewDeltas()) - baseDps
}

// measureHiddenGradients probes replayProbeStats for every character at the
// current allocation and returns the per-roll gap between real and replay-predicted DPS.
func (stats *SubstatOptimizerDetails) measureHiddenGradients(seed int64) ([][attributes.EndStatType]float64, []string) {
	iter := stats.simcfg.Settings.Iterations
	stats.simcfg.Settings.Iterations = replayProbeIterations
	defer func() { stats.simcfg.Settings.Iterations = iter }()

	base := stats.recordHits(seed)
	hidden := make([][attributes.EndStatType]float64, len(stats.charProfilesCopy))
	var log []string
	for i := range stats.charProfilesCopy {
		line := fmt.Sprintf("  hidden/roll %-12v", stats.charProfilesCopy[i].Base.Key)
		for _, s := range replayProbeStats {
			// Probe upward, or downward at the cap (swaps away from a capped stat need its
			// slope too); skip stats the character can't hold at all.
			rolls := replayProbeRolls
			if stats.charSubstatFinal[i][s]+rolls > stats.charSubstatLimits[i][s] {
				rolls = -rolls
			}
			if stats.charSubstatLimits[i][s] <= 0 || stats.charSubstatFinal[i][s]+rolls < 0 {
				continue
			}
			pred, real := stats.probeStat(seed, base, i, s, rolls)
			hidden[i][s] = (real - pred) / float64(rolls)
			line += fmt.Sprintf(" %s=%+.0f", attributes.StatTypeString[s], hidden[i][s])
		}
		stats.deriveFlatHidden(&hidden[i], base.Base(i), i)
		line += fmt.Sprintf(" | derived hp=%+.0f atk=%+.0f def=%+.0f", hidden[i][attributes.HP], hidden[i][attributes.ATK], hidden[i][attributes.DEF])
		log = append(log, line)
	}
	return hidden, log
}

// diagnoseHiddenGradients (option replay_diag=1, diagnostic only) compares, for each
// character and core substat, the team DPS change replay predicts for +2 rolls against
// the change a real same-seed sim measures, at the final allocation.
func (stats *SubstatOptimizerDetails) diagnoseHiddenGradients(seed int64, table *optstats.HitTable) []string {
	base := table.TeamDps(table.NewDeltas())
	out := []string{fmt.Sprintf("replay_diag: +2 rolls each, base=%.0f (pred = replay, real = sim, hidden = real-pred)", base)}
	for i := range stats.charProfilesCopy {
		line := fmt.Sprintf("  %-12v", stats.charProfilesCopy[i].Base.Key)
		for _, s := range append(slices.Clone(coreLiquidSubstats), attributes.ATK, attributes.HP, attributes.DEF) {
			pred, real := stats.probeStat(seed, table, i, s, 2)
			line += fmt.Sprintf(" | %s pred=%+6.0f real=%+6.0f hidden=%+6.0f", attributes.StatTypeString[s], pred, real, real-pred)
		}
		out = append(out, line)
	}
	return out
}
