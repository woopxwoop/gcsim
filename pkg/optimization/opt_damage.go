package optimization

import (
	"fmt"

	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/core/info"
)

// Calculate per-character per-substat "gradients" at initial state using finite differences
// We use ignore_burst_energy mode to remove noise from energy, and the custom damage collector
// is used to remove noise from random crit. This allows us to run a very small 25 iterations per gradient calculation
//
// TODO: Add setting which allows the user to increase the number of iterations (for cases
// with inherent randomness like Widsith or random delays)
//
// TODO: Automatically increase iteration count when stddev is very high?
func (stats *SubstatOptimizerDetails) optimizeNonERSubstats() []string {
	if stats.optimizer.optionsMap["replay"] > 0 {
		return stats.optimizeNonERSubstatsReplay()
	}
	var (
		opDebug   []string
		charDebug []string
	)
	origIter := stats.simcfg.Settings.Iterations
	stats.simcfg.Settings.IgnoreBurstEnergy = true
	stats.simcfg.Settings.Iterations = 25
	stats.simcfg.Characters = stats.charProfilesCopy

	if stats.optimizer.optionsMap["rebalance"] > 0 {
		stats.optimizer.logger.Info("Using post-prune liquid rebalance...")
	}

	for idxChar := range stats.charProfilesCopy {
		charDebug = stats.optimizeNonErSubstatsForChar(idxChar, stats.charProfilesCopy[idxChar])
		opDebug = append(opDebug, charDebug...)
	}
	stats.simcfg.Settings.IgnoreBurstEnergy = false
	stats.simcfg.Settings.Iterations = origIter
	return opDebug
}

// This calculation starts all the relevant substats at maximum allocated liquid.
// This reduces the chances of hitting a local maximum of stacking atk%/hp%/def%
// It uses a gradient to determine which substat would cause the least damage loss
// when removing. This continues until we are within the total liquid limits
// Initially substats are removed 5 or 2 at a time to speed up the computations
//
// TODO: Allow the user to specify the removal rate?
//
// TODO: Multistart gradient descent/ascent from 0 allocated liquid and compare?
func (stats *SubstatOptimizerDetails) optimizeNonErSubstatsForChar(
	idxChar int,
	char info.CharacterProfile,
) []string {
	var opDebug []string
	opDebug = append(opDebug, fmt.Sprintf("%v", char.Base.Key))

	// Reset favonius char crit rate
	if stats.charWithFavonius[idxChar] {
		stats.charProfilesCopy[idxChar].Stats[attributes.CR] -= FavCritRateBias * stats.substatValues[attributes.CR] * stats.charSubstatRarityMod[idxChar]
	}

	var relevantSubstats []attributes.Stat
	relevantSubstats = append(relevantSubstats, stats.charRelevantSubstats[idxChar]...)

	// start from max liquid in all relevant substats
	for _, substat := range relevantSubstats {
		stats.charProfilesCopy[idxChar].Stats[substat] += float64(stats.charSubstatLimits[idxChar][substat]-stats.charSubstatFinal[idxChar][substat]) *
			stats.substatValues[substat] * stats.charSubstatRarityMod[idxChar]
		stats.charSubstatFinal[idxChar][substat] = stats.charSubstatLimits[idxChar][substat]
	}

	totalSubs := stats.getCharSubstatTotal(idxChar)
	stats.optimizer.logger.Debug(char.Base.Key.String())
	stats.optimizer.logger.Debug(PrettyPrintStatsCounts(stats.charSubstatFinal[idxChar]))
	for totalSubs > stats.charTotalLiquidSubstats[idxChar] {
		amount := -1
		switch {
		case totalSubs-stats.charTotalLiquidSubstats[idxChar] >= 15:
			amount = -20 // clamped to remaining excess / current stacks in allocate
		case totalSubs-stats.charTotalLiquidSubstats[idxChar] >= 8:
			amount = -5
		case totalSubs-stats.charTotalLiquidSubstats[idxChar] >= 4:
			amount = -2
		}
		substatGradients := stats.calculateSubstatGradientsForChar(idxChar, relevantSubstats, amount)

		// loops multiple gradients while totalSubs-stats.totalLiquidSubstats >= 25
		// this should be most correct because the first 5 to 6 substats have 0 effect on dps
		for ok := true; ok; ok = totalSubs-stats.charTotalLiquidSubstats[idxChar] >= 25 {
			allocDebug := stats.allocateSomeSubstatGradientsForChar(idxChar, char, substatGradients, relevantSubstats, amount)
			totalSubs = stats.getCharSubstatTotal(idxChar)
			opDebug = append(opDebug, allocDebug...)

			// filter out substats that are at minimum
			newRelevantSubstats := []attributes.Stat{}
			newSubstatGrad := []float64{}
			removedGrad := -100000000.0
			for idxSub, substat := range relevantSubstats {
				if stats.charSubstatFinal[idxChar][substat] > 0 {
					newRelevantSubstats = append(newRelevantSubstats, substat)
					newSubstatGrad = append(newSubstatGrad, substatGradients[idxSub])
				} else {
					removedGrad = max(removedGrad, substatGradients[idxSub])
				}
			}
			// only update the charRelevantSubstats when the gradient of the removed substats is very small
			// this is used later in the opt_allstats
			if stats.getCharSubstatTotal(idxChar)-stats.charTotalLiquidSubstats[idxChar] >= 15 ||
				removedGrad >= -100 {
				stats.charRelevantSubstats[idxChar] = nil
				stats.charRelevantSubstats[idxChar] = append(stats.charRelevantSubstats[idxChar], newRelevantSubstats...)
			}
			relevantSubstats = newRelevantSubstats
			substatGradients = newSubstatGrad
		}
		stats.optimizer.logger.Debug(PrettyPrintStatsCounts(stats.charSubstatFinal[idxChar]))
	}

	// Greedy high-cap pruning over-concentrates (e.g. HP%/CD with 0 CR). Rebalance by gradient.
	if stats.optimizer.optionsMap["rebalance"] > 0 && stats.needsLiquidRebalance(idxChar) {
		// Each debug line is one roll move; no lines means the allocation is untouched.
		if rebalanceDebug := stats.rebalanceLiquidSubstatsForChar(idxChar); len(rebalanceDebug) > 0 {
			opDebug = append(opDebug, rebalanceDebug...)
			// Rolls moved into stats the prune dropped, so the fine-tune candidate list
			// from the prune is stale. Leave it alone otherwise: rebuilding it re-adds
			// zero-gradient stats (HP% on ATK scalers) and costs a probe sim each.
			stats.charRelevantSubstats[idxChar] = stats.finalizeRelevantSubstats(idxChar)
		}
	}

	opDebug = append(opDebug, PrettyPrintStatsCounts(stats.charSubstatFinal[idxChar]))
	stats.optimizer.logger.Debug(char.Base.Key, " has relevant substats:", stats.charRelevantSubstats[idxChar])
	return opDebug
}

var allLiquidSubstats = []attributes.Stat{
	attributes.HPP,
	attributes.HP,
	attributes.DEFP,
	attributes.DEF,
	attributes.ATKP,
	attributes.ATK,
	attributes.CR,
	attributes.CD,
	attributes.EM,
}

// Core scaling stats always eligible to receive liquid during rebalance / fine-tune.
var coreLiquidSubstats = []attributes.Stat{
	attributes.HPP,
	attributes.ATKP,
	attributes.CR,
	attributes.CD,
	attributes.EM,
}

const (
	// richLiquidStack is the liquid count at which a substat is considered over-stacked
	// and may donate rolls during rebalance.
	richLiquidStack = 8
	// minSwapGain is the expected-DPS gain a swap must clear to be taken. Matches the ER
	// fine-tune floor in opt_allstats and keeps gradient noise from driving swaps.
	minSwapGain = 100.0
)

// finalizeRelevantSubstats builds the per-char list used by ER fine-tune: core scaling
// stats that can still change, plus any non-core stat that still holds liquid.
func (stats *SubstatOptimizerDetails) finalizeRelevantSubstats(idxChar int) []attributes.Stat {
	seen := make(map[attributes.Stat]bool)
	var out []attributes.Stat
	for _, substat := range coreLiquidSubstats {
		if stats.charSubstatFinal[idxChar][substat] < stats.charSubstatLimits[idxChar][substat] ||
			stats.charSubstatFinal[idxChar][substat] > 0 {
			out = append(out, substat)
			seen[substat] = true
		}
	}
	for _, substat := range allLiquidSubstats {
		if !seen[substat] && stats.charSubstatFinal[idxChar][substat] > 0 {
			out = append(out, substat)
		}
	}
	return out
}

// starvedCoreSubstats returns core scalers that hold no liquid but are allowed some.
func (stats *SubstatOptimizerDetails) starvedCoreSubstats(idxChar int) []attributes.Stat {
	var out []attributes.Stat
	for _, substat := range coreLiquidSubstats {
		if stats.charSubstatFinal[idxChar][substat] == 0 &&
			stats.charSubstatLimits[idxChar][substat] > 0 {
			out = append(out, substat)
		}
	}
	return out
}

// richDonorSubstats returns substats stacked high enough to donate during rebalance.
// Favonius holders never donate CR (they need it for proc chance).
func (stats *SubstatOptimizerDetails) richDonorSubstats(idxChar int) []attributes.Stat {
	var out []attributes.Stat
	for _, substat := range allLiquidSubstats {
		if stats.charWithFavonius[idxChar] && substat == attributes.CR {
			continue
		}
		if stats.charSubstatFinal[idxChar][substat] >= richLiquidStack {
			out = append(out, substat)
		}
	}
	return out
}

// needsLiquidRebalance is true when prune left a core scaler empty while another
// liquid is heavily stacked — the high-cap over-concentration case rebalance fixes.
func (stats *SubstatOptimizerDetails) needsLiquidRebalance(idxChar int) bool {
	return len(stats.richDonorSubstats(idxChar)) > 0 && len(stats.starvedCoreSubstats(idxChar)) > 0
}

// moveLiquid transfers amount liquid rolls from one substat to another, keeping the
// roll counts and the character's stat profile in sync.
func (stats *SubstatOptimizerDetails) moveLiquid(idxChar int, from, to attributes.Stat, amount int) {
	mod := stats.charSubstatRarityMod[idxChar]
	stats.charSubstatFinal[idxChar][from] -= amount
	stats.charProfilesCopy[idxChar].Stats[from] -= float64(amount) * stats.substatValues[from] * mod
	stats.charSubstatFinal[idxChar][to] += amount
	stats.charProfilesCopy[idxChar].Stats[to] += float64(amount) * stats.substatValues[to] * mod
}

// rebalanceLiquidSubstatsForChar moves liquid from the least costly donor substat
// onto the most valuable under-cap receiver while the swap improves expected DPS.
// This recovers from high indiv_liquid_cap over-concentration (e.g. max HP%+CD, zero CR).
//
// Swaps use a binary jump schedule (8, 4, 2, 1), including into CR.
// Candidate sets stay small: only rich donors and starved core receivers.
// CR hard-caps at 100%, so after a CR fill we peel excess one roll at a time
// (skipped for Fav — CR is never donated).
func (stats *SubstatOptimizerDetails) rebalanceLiquidSubstatsForChar(idxChar int) []string {
	var opDebug []string
	jumpSchedule := []int{8, 4, 2, 1}

	lastDonor, lastReceiver := attributes.NoStat, attributes.NoStat
	filledCR := false
	for _, jump := range jumpSchedule {
		donors := stats.richDonorSubstats(idxChar)
		receivers := stats.starvedCoreSubstats(idxChar)
		if len(donors) == 0 || len(receivers) == 0 {
			break
		}

		// One baseline for both donor (-1) and receiver (+1) probes — same allocation.
		seed, initialMean := stats.evalExpectedDpsBaseline()
		lossGradients := stats.calculateSubstatGradientsForCharWithBaseline(idxChar, donors, -1, seed, initialMean)
		gainGradients := stats.calculateSubstatGradientsForCharWithBaseline(idxChar, receivers, 1, seed, initialMean)

		// Forbid immediately reversing the last swap (gradient noise A→B then B→A).
		bestNet := minSwapGain
		bestDonor, bestReceiver := attributes.NoStat, attributes.NoStat
		for i, donor := range donors {
			for j, receiver := range receivers {
				if donor == receiver || (donor == lastReceiver && receiver == lastDonor) {
					continue
				}
				if net := gainGradients[j] + lossGradients[i]; net > bestNet {
					bestNet, bestDonor, bestReceiver = net, donor, receiver
				}
			}
		}
		if bestDonor == attributes.NoStat {
			break
		}

		amount := jump
		// Strip CR one at a time if it is the donor; large CR fills are peeled after.
		if bestDonor == attributes.CR {
			amount = 1
		}
		room := stats.charSubstatLimits[idxChar][bestReceiver] - stats.charSubstatFinal[idxChar][bestReceiver]
		amount = min(amount, stats.charSubstatFinal[idxChar][bestDonor], room)
		if amount < 1 {
			break
		}

		stats.moveLiquid(idxChar, bestDonor, bestReceiver, amount)
		lastDonor, lastReceiver = bestDonor, bestReceiver
		filledCR = filledCR || bestReceiver == attributes.CR
		opDebug = append(opDebug, fmt.Sprintf(
			"Rebalanced %d %v -> %v (net=%.1f)",
			amount, attributes.StatTypeString[bestDonor], attributes.StatTypeString[bestReceiver], bestNet,
		))
	}

	if filledCR && !stats.charWithFavonius[idxChar] {
		opDebug = append(opDebug, stats.peelExcessCritRate(idxChar)...)
	}
	return opDebug
}

// peelExcessCritRate walks back CR one roll at a time after a large CR fill, moving
// each roll onto the best under-cap core while the swap still improves expected DPS.
func (stats *SubstatOptimizerDetails) peelExcessCritRate(idxChar int) []string {
	var opDebug []string

	for stats.charSubstatFinal[idxChar][attributes.CR] > 0 {
		var receivers []attributes.Stat
		for _, substat := range coreLiquidSubstats {
			if substat != attributes.CR &&
				stats.charSubstatFinal[idxChar][substat] < stats.charSubstatLimits[idxChar][substat] {
				receivers = append(receivers, substat)
			}
		}
		if len(receivers) == 0 {
			break
		}

		seed, initialMean := stats.evalExpectedDpsBaseline()
		lossCR := stats.calculateSubstatGradientsForCharWithBaseline(
			idxChar, []attributes.Stat{attributes.CR}, -1, seed, initialMean,
		)[0]
		gainGradients := stats.calculateSubstatGradientsForCharWithBaseline(
			idxChar, receivers, 1, seed, initialMean,
		)

		bestNet := minSwapGain
		bestReceiver := attributes.NoStat
		for j, receiver := range receivers {
			if net := gainGradients[j] + lossCR; net > bestNet {
				bestNet, bestReceiver = net, receiver
			}
		}
		if bestReceiver == attributes.NoStat {
			break
		}

		stats.moveLiquid(idxChar, attributes.CR, bestReceiver, 1)
		opDebug = append(opDebug, fmt.Sprintf(
			"Peeled 1 cr -> %v (net=%.1f)",
			attributes.StatTypeString[bestReceiver], bestNet,
		))
	}
	return opDebug
}
