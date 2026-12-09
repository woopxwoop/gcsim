package optimization

import (
	"fmt"
	"sort"

	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/core/info"
)

// Calculate per-character per-substat "gradients" at initial state using finite differences
func (stats *SubstatOptimizerDetails) optimizeERAndDMGSubstats() []string {
	var (
		opDebug   []string
		charDebug []string
	)

	stats.simcfg.Characters = stats.charProfilesCopy

	// Paired-test baseline runs of the current team allocation, carried from one decision to
	// the next so an accepted swap's runs become the following baseline.
	var pairedBase []pairedBatch
	for idxChar := range stats.charProfilesCopy {
		charDebug = stats.optimizeERAndDMGSubstatsForChar(idxChar, stats.charProfilesCopy[idxChar], &pairedBase)
		opDebug = append(opDebug, charDebug...)
	}
	return opDebug
}

// This function assumes that there are now all subs allocated. For every sub of ER we gain, we will lose one sub of damage
// We compare the damage loss of 1 DMG sub against the damage gain of 1 ER sub.
// We deallocate that DMG sub and allocate 1 ER sub if it would be an overall gain
// Repeat until we cannot allocate ER subs or the DMG loss would be greater than the gain
// The ER dmg gain is prone to noise, so we need to do more iterations
//
// We also check if losing an ER sub and gaining a DMG sub is an overall gain. This will cover when the initial ER heuristic fails
// due to if .char.burst.ready { char burst; } lines not being modified as recommended.
func (stats *SubstatOptimizerDetails) optimizeERAndDMGSubstatsForChar(
	idxChar int,
	char info.CharacterProfile,
	pairedBase *[]pairedBatch,
) []string {
	var opDebug []string
	opDebug = append(opDebug, fmt.Sprintf("%v", char.Base.Key))

	relevantSubstats := stats.charRelevantSubstats[idxChar]

	totalSubs := stats.getCharSubstatTotal(idxChar)
	if totalSubs != stats.charTotalLiquidSubstats[idxChar] {
		opDebug = append(opDebug, fmt.Sprint("Character has", totalSubs, "total liquid subs allocated but expected", stats.charTotalLiquidSubstats[idxChar]))
	}

	// er_paired: 0 = legacy (sum of two independently seeded gradients), 1 = sequential paired
	// swap test that accepts a swap only when its gain clears er_accept_z standard errors.
	paired := stats.optimizer.optionsMap["er_paired"] > 0
	acceptZ := stats.optimizer.optionsMap["er_accept_z"]

	addedEr := false
	// Check if adding ER subs adds damage
	for stats.charMaxExtraERSubs[idxChar] > 0.0 && stats.charSubstatFinal[idxChar][attributes.ER] < stats.charSubstatLimits[idxChar][attributes.ER] {
		origIter := stats.simcfg.Settings.Iterations
		stats.simcfg.Settings.IgnoreBurstEnergy = true
		stats.simcfg.Settings.Iterations = 25
		substatGradients := stats.calculateSubstatGradientsForChar(idxChar, relevantSubstats, -1)
		stats.simcfg.Settings.IgnoreBurstEnergy = false
		erGainGradient := []float64{0}
		if !paired {
			stats.simcfg.Settings.Iterations = 200
			erGainGradient = stats.calculateSubstatGradientsForChar(idxChar, []attributes.Stat{attributes.ER}, 1)
		}
		stats.simcfg.Settings.Iterations = origIter
		lowestLoss := -999999999999.0
		lowestSub := attributes.NoStat
		for idxSubstat, gradient := range substatGradients {
			substat := relevantSubstats[idxSubstat]
			if stats.charSubstatFinal[idxChar][substat] > 0 && gradient > lowestLoss {
				lowestLoss = gradient
				lowestSub = substat
			}
		}
		if lowestSub == attributes.NoStat {
			break
		}

		if paired {
			moves, movedBase := stats.pairedAddERMoves(idxChar, relevantSubstats, substatGradients, acceptZ, pairedBase, &opDebug)
			if moves == nil {
				break
			}
			addedEr = true
			stats.applyMoves(idxChar, moves)
			*pairedBase = movedBase
			stats.charMaxExtraERSubs[idxChar] -= float64(len(moves))
			continue
		}

		// If the overall damage gain is less than 0, we are done
		if erGainGradient[0]+lowestLoss <= 0 {
			break
		}
		addedEr = true

		stats.charSubstatFinal[idxChar][lowestSub] -= 1
		stats.charProfilesCopy[idxChar].Stats[lowestSub] -= float64(1) * stats.substatValues[lowestSub] * stats.charSubstatRarityMod[idxChar]

		stats.charSubstatFinal[idxChar][attributes.ER] += 1
		stats.charProfilesCopy[idxChar].Stats[attributes.ER] += float64(1) * stats.substatValues[attributes.ER] * stats.charSubstatRarityMod[idxChar]
		stats.charMaxExtraERSubs[idxChar] -= 1
	}

	// Check if removing ER subs adds damage
	// We use less iterations and a higher threshold here because we prefer having more ER for better stddev.
	// This should help cover the case where users don't apply the suggestions to modify .char.burst.ready into
	// their intended rotation change. This still might get stuck in a local minima.
	// TODO: How to adjust for local minima?
	for !addedEr && stats.charSubstatFinal[idxChar][attributes.ER] > 0 {
		origIter := stats.simcfg.Settings.Iterations
		stats.simcfg.Settings.IgnoreBurstEnergy = true
		stats.simcfg.Settings.Iterations = 25
		substatGradients := stats.calculateSubstatGradientsForChar(idxChar, relevantSubstats, 1)
		stats.simcfg.Settings.IgnoreBurstEnergy = false
		erGainGradient := []float64{0}
		if !paired {
			stats.simcfg.Settings.Iterations = 100
			erGainGradient = stats.calculateSubstatGradientsForChar(idxChar, []attributes.Stat{attributes.ER}, -1)
		}
		stats.simcfg.Settings.Iterations = origIter
		largestGain := -999999999999.0
		largestSub := attributes.NoStat
		for idxSubstat, gradient := range substatGradients {
			substat := relevantSubstats[idxSubstat]
			if stats.charSubstatFinal[idxChar][substat] < stats.charSubstatLimits[idxChar][substat] && gradient > largestGain {
				largestGain = gradient
				largestSub = substat
			}
		}
		if largestSub == attributes.NoStat {
			break
		}

		if paired {
			moves := []liquidMove{{from: attributes.ER, to: largestSub}}
			est, movedBase := stats.pairedMoveGain(idxChar, moves, minSwapGain, pairedBase)
			opDebug = append(opDebug, fmt.Sprintf("-er +%v: %v", largestSub, est))
			if !est.above(minSwapGain, acceptZ) {
				break
			}
			stats.applyMoves(idxChar, moves)
			*pairedBase = movedBase
			stats.charMaxExtraERSubs[idxChar] += 1
			continue
		} else if erGainGradient[0]+largestGain <= minSwapGain {
			// If the overall damage gain is less than 100, we are done
			break
		}

		stats.charSubstatFinal[idxChar][largestSub] += 1
		stats.charProfilesCopy[idxChar].Stats[largestSub] += float64(1) * stats.substatValues[largestSub] * stats.charSubstatRarityMod[idxChar]

		stats.charSubstatFinal[idxChar][attributes.ER] -= 1
		stats.charProfilesCopy[idxChar].Stats[attributes.ER] -= float64(1) * stats.substatValues[attributes.ER] * stats.charSubstatRarityMod[idxChar]
		stats.charMaxExtraERSubs[idxChar] += 1
	}

	opDebug = append(opDebug, "Final "+PrettyPrintStatsCounts(stats.charSubstatFinal[idxChar]))
	return opDebug
}

// erLookahead is how many ER rolls the paired add step will test at once before giving up.
// Burst uptime is a step function of ER: one roll often changes nothing while the second
// crosses an energy breakpoint, and a one-roll greedy test then stops (or not) depending on
// noise in a near-zero first step.
const erLookahead = 2

// pairedAddERMoves picks the smallest ER addition (1..erLookahead rolls, donors cheapest
// first by the ignore-energy gradients) whose paired DPS gain clears zero by acceptZ standard
// errors, or nil if none does.
// It also returns the moved allocation's runs, the baseline for the next decision.
func (stats *SubstatOptimizerDetails) pairedAddERMoves(
	idxChar int,
	relevantSubstats []attributes.Stat,
	lossGradients []float64,
	acceptZ float64,
	pairedBase *[]pairedBatch,
	opDebug *[]string,
) ([]liquidMove, []pairedBatch) {
	// Gradients are DPS changes from removing one roll, so the largest is the cheapest donor.
	sorted := newSlice(lossGradients...)
	sort.Sort(sort.Reverse(sorted))
	var donors []attributes.Stat
	for _, i := range sorted.idx {
		if relevantSubstats[i] != attributes.ER && stats.charSubstatFinal[idxChar][relevantSubstats[i]] > 0 {
			donors = append(donors, relevantSubstats[i])
		}
	}
	for rolls := 1; rolls <= erLookahead && float64(rolls) <= max(stats.charMaxExtraERSubs[idxChar], 1); rolls++ {
		moves := stats.erAddMoves(idxChar, donors, rolls)
		if moves == nil {
			return nil, nil
		}
		est, moved := stats.pairedMoveGain(idxChar, moves, 0, pairedBase)
		*opDebug = append(*opDebug, fmt.Sprintf("+%d er: %v", rolls, est))
		if est.above(0, acceptZ) {
			return moves, moved
		}
	}
	return nil, nil
}
