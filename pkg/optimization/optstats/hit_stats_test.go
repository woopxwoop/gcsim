package optstats

import (
	"context"
	"math"
	"testing"

	"github.com/genshinsim/gcsim/pkg/core/attacks"
	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/core/combat"
	"github.com/genshinsim/gcsim/pkg/core/info"
	"github.com/genshinsim/gcsim/pkg/gcs/ast"
	"github.com/genshinsim/gcsim/pkg/gcs/parser"
	"github.com/genshinsim/gcsim/pkg/simulator"
)

// Wriothesley solo: every hit is a direct talent hit, so replay must be exact.
const replayTestCfg = `options swap_delay=12 iteration=20;
wrio char lvl=90/90 cons=6 talent=10,10,10;
wrio add weapon="cashflow" refine=5 lvl=90/90;
wrio add set="mh" count=4;
wrio add stats hp=4780 atk=311 atk%=0.466 cryo%=0.466 cd=0.622;
wrio add stats atk%=0.0496*10 cr=0.0331*8 cd=0.0662*10;
energy every interval=480,720 amount=1;
target lvl=100 resist=0.1 radius=2 pos=0,2.4 hp=999999999;
active wrio;
for let i=0; i<4; i=i+1 {
  wrio skill, attack:5, charge, jump, attack:5, charge, jump, attack:5, charge;
  if .wrio.burst.ready && .wrio.energy == .wrio.energymax { wrio dash, burst; }
}`

func recordTable(t *testing.T, file *ast.File, simcfg *info.ActionList, gcsl ast.Node, seed int64) *HitTable {
	t.Helper()
	table := NewHitTable(len(simcfg.Characters))
	_, err := RunWithConfigCustomStats(context.Background(), replayTestCfg, file, simcfg, gcsl, simulator.Options{}, seed, OptimizerHitStat, table.Add)
	if err != nil {
		t.Fatalf("sim failed: %v", err)
	}
	table.Flush()
	return table
}

// simExpectedDps is the ground truth: the optimizer's existing expected-DPS collector,
// which shares no code with replay (so a replay formula bug can't cancel out).
func simExpectedDps(t *testing.T, file *ast.File, simcfg *info.ActionList, gcsl ast.Node, seed int64) float64 {
	t.Helper()
	agg := NewDamageAggBuffer(simcfg)
	_, err := RunWithConfigCustomStats(context.Background(), replayTestCfg, file, simcfg, gcsl, simulator.Options{}, seed, OptimizerDmgStat, agg.Add)
	if err != nil {
		t.Fatalf("sim failed: %v", err)
	}
	sum := 0.0
	for _, v := range agg.ExpectedDps {
		sum += v
	}
	return sum / float64(len(agg.ExpectedDps))
}

// Replay's predicted DPS must equal a real same-seed sim's, measured by an independent
// collector, for every stat that feeds the damage formula directly.
func TestReplayMatchesSimForDirectHits(t *testing.T) {
	file := ast.NewFile()
	simcfg, gcsl, err := parser.New(file, replayTestCfg).Parse()
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	simcfg.Settings.IgnoreBurstEnergy = true
	const seed = 12345

	base := recordTable(t, file, simcfg, gcsl, seed)
	baseDps := base.TeamDps(base.NewDeltas())
	t.Logf("base DPS %.1f from %d distinct hits", baseDps, len(base.hits))
	simBase := simExpectedDps(t, file, simcfg, gcsl, seed)
	if baseDps <= 0 || math.Abs(baseDps-simBase) > 1e-6*simBase {
		t.Fatalf("replay at zero delta = %.3f, independent collector = %.3f; must match", baseDps, simBase)
	}

	for _, tc := range []struct {
		stat attributes.Stat
		add  float64
	}{
		{attributes.ATKP, 0.0496 * 3},
		{attributes.ATK, 16.54 * 3},
		{attributes.CR, 0.0331 * 3},
		{attributes.CR, 0.0331 * 30}, // pushes CR past 100%: the clamp must apply
		{attributes.CD, 0.0662 * 3},
		{attributes.EM, 19.82 * 3}, // Wriothesley doesn't scale on EM: both must be 0
	} {
		deltas := base.NewDeltas()
		deltas[0][tc.stat] = tc.add
		pred := base.TeamDps(deltas) - baseDps

		simcfg.Characters[0].Stats[tc.stat] += tc.add
		real := simExpectedDps(t, file, simcfg, gcsl, seed) - simBase
		simcfg.Characters[0].Stats[tc.stat] -= tc.add

		if math.Abs(pred-real) > 1e-6*baseDps {
			t.Errorf("%v +%v: replay predicted %+.3f DPS, sim measured %+.3f", attributes.StatTypeString[tc.stat], tc.add, pred, real)
		}
	}
}

func TestRecordCRRecoversOverCap(t *testing.T) {
	for _, tc := range []struct {
		clamped, atHit float64
		seen           bool
		want           float64
	}{
		{0.6, 0.6, true, 0.6},
		{1, 1.3, true, 1.3},   // clamp hid 30% over cap
		{1, 1.3, false, 1},    // no OnEnemyHit seen: keep the clamped value
		{0, -0.2, true, -0.2}, // negative CR also recovered
	} {
		if got := recordCR(tc.clamped, tc.atHit, tc.seen); got != tc.want {
			t.Errorf("recordCR(%v, %v, %v) = %v, want %v", tc.clamped, tc.atHit, tc.seen, got, tc.want)
		}
	}
}

func TestTransformativeScalesWithReactionFormula(t *testing.T) {
	h := HitRecord{Kind: kindTransformative, Actor: 0, Lvl: 90, EM: 200, ReactBonus: 0.15, Recorded: 1000}
	deltas := make(Deltas, 1)
	if got := h.Expected(deltas); got != h.Recorded {
		t.Fatalf("zero delta: got %v, want recorded %v", got, h.Recorded)
	}
	deltas[0][attributes.EM] = 100
	rb := fixedReactBonus(h.ReactBonus)
	now, _ := combat.CalcReactionDmg(90, rb, info.AttackInfo{}, 300)
	was, _ := combat.CalcReactionDmg(90, rb, info.AttackInfo{}, 200)
	if got, want := h.Expected(deltas), 1000*now/was; math.Abs(got-want) > 1e-9 {
		t.Errorf("+100 EM: got %v, want %v", got, want)
	}
}

func TestPooledReranksContributors(t *testing.T) {
	h := HitRecord{Kind: kindPooled, Tag: attacks.AttackTagReactionLunarCharge, NContrib: 2, Recorded: 500}
	h.Contrib[0] = contribution{Actor: 0, Lvl: 90, EM: 600}
	h.Contrib[1] = contribution{Actor: 1, Lvl: 90, EM: 100}
	h.PooledS0 = h.pooledScore(nil)

	deltas := make(Deltas, 2)
	if got := h.Expected(deltas); math.Abs(got-h.Recorded) > 1e-9 {
		t.Fatalf("zero delta: got %v, want recorded %v", got, h.Recorded)
	}

	// Give the weaker contributor enough EM to overtake: it must take the top weight.
	deltas[1][attributes.EM] = 1000
	ai := info.AttackInfo{AttackTag: h.Tag}
	top := combat.CalcSpecialReactionDmg(90, 0, ai, 1100)
	second := combat.CalcSpecialReactionDmg(90, 0, ai, 600)
	w := []float64{0.6, 0.3}
	want := h.Recorded * (w[0]*top + w[1]*second) / h.PooledS0
	if got := h.Expected(deltas); math.Abs(got-want) > 1e-9 {
		t.Errorf("overtake: got %v, want %v", got, want)
	}
}

// From an over-cap baseline, removing CR only costs damage once CR drops below 100%.
// Replay only knows that if the pre-clamp CR was recorded (Enemy.calc clamps in place).
func TestReplayRecoversOverCapCritRate(t *testing.T) {
	file := ast.NewFile()
	simcfg, gcsl, err := parser.New(file, replayTestCfg).Parse()
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	simcfg.Settings.IgnoreBurstEnergy = true
	simcfg.Characters[0].Stats[attributes.CR] += 0.4
	const seed = 777

	base := recordTable(t, file, simcfg, gcsl, seed)
	simBase := simExpectedDps(t, file, simcfg, gcsl, seed)
	for _, rolls := range []float64{-4, -10, -16} {
		deltas := base.NewDeltas()
		deltas[0][attributes.CR] = 0.0331 * rolls
		pred := base.TeamDps(deltas) - base.TeamDps(base.NewDeltas())

		simcfg.Characters[0].Stats[attributes.CR] += 0.0331 * rolls
		real := simExpectedDps(t, file, simcfg, gcsl, seed) - simBase
		simcfg.Characters[0].Stats[attributes.CR] -= 0.0331 * rolls

		if math.Abs(pred-real) > 1e-6*simBase {
			t.Errorf("cr %+v rolls from over cap: replay predicted %+.3f DPS, sim measured %+.3f", rolls, pred, real)
		}
	}
}
