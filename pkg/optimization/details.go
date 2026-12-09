package optimization

import (
	"context"
	"sort"
	"time"

	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/core/info"
	"github.com/genshinsim/gcsim/pkg/core/keys"
	"github.com/genshinsim/gcsim/pkg/gcs/ast"
	"github.com/genshinsim/gcsim/pkg/optimization/optstats"
	"github.com/genshinsim/gcsim/pkg/simulator"
)

type Ordered interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 | ~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr | ~float32 | ~float64 | ~string
}
type SubstatOptimizerDetails struct {
	artifactSets4Star       []keys.Set
	substatValues           []float64
	mainstatValues          []float64
	mainstatTol             float64
	fourstarMod             float64
	charSubstatFinal        [][]int
	charSubstatLimits       [][]int
	charTotalLiquidSubstats []int
	charSubstatRarityMod    []float64
	charProfilesInitial     []info.CharacterProfile
	charWithFavonius        []bool
	charProfilesERBaseline  []info.CharacterProfile
	charRelevantSubstats    [][]attributes.Stat
	charProfilesCopy        []info.CharacterProfile
	charMaxExtraERSubs      []float64
	file                    *ast.File
	simcfg                  *info.ActionList
	gcsl                    ast.Node
	simopt                  simulator.Options
	cfg                     string
	fixedSubstatCount       int
	indivSubstatLiquidCap   int
	totalLiquidSubstats     int
	optimizer               *SubstatOptimizer
}

func (stats *SubstatOptimizerDetails) allocateSomeSubstatGradientsForChar(
	idxChar int,
	_ info.CharacterProfile,
	substatGradient []float64,
	relevantSubstats []attributes.Stat,
	amount int,
) []string {
	var opDebug []string
	sorted := newSlice(substatGradient...)
	sort.Sort(sort.Reverse(sorted))

	totalSubs := stats.getCharSubstatTotal(idxChar)
	budget := stats.charTotalLiquidSubstats[idxChar]
	excess := totalSubs - budget

	for _, idxSubstat := range sorted.idx {
		substat := relevantSubstats[idxSubstat]

		if amount > 0 {
			if stats.charSubstatFinal[idxChar][substat] < stats.charSubstatLimits[idxChar][substat] {
				stats.charSubstatFinal[idxChar][substat] += amount
				stats.charProfilesCopy[idxChar].Stats[substat] += float64(amount) * stats.substatValues[substat] * stats.charSubstatRarityMod[idxChar]
				return opDebug
			}
		}

		// Never remove more than this substat has, and never go below the liquid budget.
		// Coarse steps (e.g. -20 when excess is only 15) previously overshot and left liquid unspent.
		if stats.charSubstatFinal[idxChar][substat] > 0 && excess > 0 {
			maxRemove := -min(stats.charSubstatFinal[idxChar][substat], excess)
			removeAmount := max(amount, maxRemove)
			stats.charSubstatFinal[idxChar][substat] += removeAmount
			stats.charProfilesCopy[idxChar].Stats[substat] += float64(removeAmount) * stats.substatValues[substat] * stats.charSubstatRarityMod[idxChar]
			return opDebug
		}
	}

	// TODO: No relevant substat can be allocated/deallocated, alloc/dealloc some random other substat??
	opDebug = append(opDebug, "Couldn't alloc/dealloc anything?????")
	return opDebug
}

func (stats *SubstatOptimizerDetails) calculateSubstatGradientsForChar(
	idxChar int,
	relevantSubstats []attributes.Stat,
	amount int,
) []float64 {
	seed, initialMean := stats.evalExpectedDpsBaseline()
	return stats.calculateSubstatGradientsForCharWithBaseline(idxChar, relevantSubstats, amount, seed, initialMean)
}

// evalExpectedDpsBaseline runs one expected-DPS sim at the current allocation and returns
// (seed, mean expected DPS) for finite-difference probes that must share that baseline.
func (stats *SubstatOptimizerDetails) evalExpectedDpsBaseline() (seed int64, initialMean float64) {
	stats.simcfg.Characters = stats.charProfilesCopy
	seed = time.Now().UnixNano()
	init := optstats.NewDamageAggBuffer(stats.simcfg)
	_, err := optstats.RunWithConfigCustomStats(context.TODO(), stats.cfg, stats.file, stats.simcfg, stats.gcsl, stats.simopt, seed, optstats.OptimizerDmgStat, init.Add)
	if err != nil {
		stats.optimizer.logger.Fatal(err.Error())
	}
	init.Flush()
	// TODO: Test if median or mean gives better results
	return seed, mean(init.ExpectedDps)
}

func (stats *SubstatOptimizerDetails) calculateSubstatGradientsForCharWithBaseline(
	idxChar int,
	relevantSubstats []attributes.Stat,
	amount int,
	seed int64,
	initialMean float64,
) []float64 {
	substatGradients := make([]float64, len(relevantSubstats))
	// Probes run sequentially and must stay that way: they mutate the shared
	// charProfilesCopy in place, and RunWithConfigCustomStats shares stats.file.
	stats.simcfg.Characters = stats.charProfilesCopy
	for idxSubstat, substat := range relevantSubstats {
		delta := float64(amount) * stats.substatValues[substat] * stats.charSubstatRarityMod[idxChar]
		stats.charProfilesCopy[idxChar].Stats[substat] += delta

		a := optstats.NewDamageAggBuffer(stats.simcfg)
		_, err := optstats.RunWithConfigCustomStats(context.TODO(), stats.cfg, stats.file, stats.simcfg, stats.gcsl, stats.simopt, seed, optstats.OptimizerDmgStat, a.Add)
		if err != nil {
			stats.optimizer.logger.Fatal(err.Error())
		}
		a.Flush()

		substatGradients[idxSubstat] = mean(a.ExpectedDps) - initialMean
		// Favonius holders need enough CR to proc reliably: strongly favor CR while the
		// probe touches rolls below FavCritRateAllocTarget (fixed+liquid), but stop
		// biasing above it so CR isn't pinned at the liquid cap.
		if stats.simcfg.Settings.IgnoreBurstEnergy && stats.charWithFavonius[idxChar] && substat == attributes.CR {
			crRolls := stats.fixedSubstatCount + stats.charSubstatFinal[idxChar][attributes.CR]
			if min(crRolls, crRolls+amount) < FavCritRateAllocTarget {
				substatGradients[idxSubstat] += 1000 * float64(amount)
			}
		}

		stats.charProfilesCopy[idxChar].Stats[substat] -= delta
	}
	return substatGradients
}

func (stats *SubstatOptimizerDetails) setInitialSubstats(fixedSubstatCount int) {
	stats.cloneStatsWithFixedAllocations(fixedSubstatCount)
	stats.calculateERBaseline()
}

// Copy to save initial character state with fixed allocations (2 of each substat)
func (stats *SubstatOptimizerDetails) cloneStatsWithFixedAllocations(fixedSubstatCount int) {
	for i := range stats.simcfg.Characters {
		stats.charProfilesInitial[i] = stats.simcfg.Characters[i].Clone()
		for idxStat, stat := range stats.substatValues {
			if stat == 0 {
				continue
			}
			stats.charProfilesInitial[i].Stats[idxStat] += float64(fixedSubstatCount) * stat * stats.charSubstatRarityMod[i]
		}
	}
}
