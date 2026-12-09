package optstats

import (
	"slices"

	"github.com/genshinsim/gcsim/pkg/core"
	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/core/event"
	"github.com/genshinsim/gcsim/pkg/core/info"
)

type CustomDamageStatsBuffer struct {
	ExpectedDmgCumu []float64
	duration        int
	seed            int64
}

func OptimizerDmgStat(core *core.Core) (CollectorCustomStats[CustomDamageStatsBuffer], error) {
	out := CustomDamageStatsBuffer{
		ExpectedDmgCumu: make([]float64, len(core.Player.Chars())),
	}

	core.Events.Subscribe(event.OnEnemyDamage, func(args ...any) {
		target := args[0].(info.Target)
		attack := args[1].(*info.AttackEvent)
		damage := args[2].(float64)
		crit := args[3].(bool)

		// TODO: validate if this is still true?
		// No need to pull damage stats for non-enemies
		if target.Type() != info.TargettableEnemy {
			return
		}
		cr := attack.Snapshot.Stats[attributes.CR]
		cd := attack.Snapshot.Stats[attributes.CD]

		// TODO: Do we need to ensure that 1 + cd > 0 ?
		if crit && 1+cd > 0 {
			damage /= (1 + cd)
		}
		out.ExpectedDmgCumu[attack.Info.ActorIndex] += damage * (1.0 + cr*cd)
	}, "substat-opt-dmg-log")
	return &out, nil
}

func (b CustomDamageStatsBuffer) Flush(core *core.Core) CustomDamageStatsBuffer {
	b.duration = core.F
	b.seed = core.Seed
	return b
}

type CustomDamageAggBuffer struct {
	ExpectedDps     []float64
	CharExpectedDps [][]float64
	// BySeed maps each iteration's sim seed to its total expected DPS. Workers finish out
	// of order, so this is what lets two runs started from the same seed be paired per
	// iteration (ExpectedDps is sorted on Flush and loses that alignment).
	BySeed map[int64]float64
}

func NewDamageAggBuffer(cfg *info.ActionList) CustomDamageAggBuffer {
	charCount := len(cfg.Characters)
	return CustomDamageAggBuffer{
		CharExpectedDps: make([][]float64, charCount),
		BySeed:          make(map[int64]float64),
	}
}

func (agg *CustomDamageAggBuffer) Add(b CustomDamageStatsBuffer) {
	charCount := len(b.ExpectedDmgCumu)
	totalExpectedDPS := 0.0
	for i := range charCount {
		charExpectedDps := b.ExpectedDmgCumu[i] / (float64(b.duration) / 60.0)
		agg.CharExpectedDps[i] = append(agg.CharExpectedDps[i], charExpectedDps)
		totalExpectedDPS += charExpectedDps
	}
	agg.ExpectedDps = append(agg.ExpectedDps, totalExpectedDPS)
	if agg.BySeed != nil {
		agg.BySeed[b.seed] = totalExpectedDPS
	}
}

func (agg *CustomDamageAggBuffer) Flush() {
	charCount := len(agg.CharExpectedDps)
	for i := range charCount {
		slices.Sort(agg.CharExpectedDps[i])
	}
	slices.Sort(agg.ExpectedDps)
}
