package optstats

import (
	"slices"

	"github.com/genshinsim/gcsim/pkg/core"
	"github.com/genshinsim/gcsim/pkg/core/attacks"
	"github.com/genshinsim/gcsim/pkg/core/attributes"
	"github.com/genshinsim/gcsim/pkg/core/combat"
	"github.com/genshinsim/gcsim/pkg/core/event"
	"github.com/genshinsim/gcsim/pkg/core/info"
	"github.com/genshinsim/gcsim/pkg/reactable"
)

// Hit replay: record every damage instance once, then re-evaluate the damage formula
// for a substat change without re-running the sim.
//
// Each hit's damage is split into the part substats can change (scaling stat, EM terms,
// crit) and a remainder factor K that absorbs everything else (DEF, RES, damage-group
// multiplier, elevation). EM terms reuse gcsim's own reaction formulas from pkg/core/combat.
//
// Replay does NOT see stat-dependent effects outside the hit (stat conversions, buffs
// scaling off a teammate's stats, CR-triggered procs) or rotation changes; callers
// re-record at the new allocation to pick those up.

// Deltas holds per-character substat additions in stat units (e.g. 0.0331 per CR roll),
// indexed [character][attributes.Stat].
type Deltas [][attributes.EndStatType]float64

type hitKind uint8

const (
	kindFrozen         hitKind = iota // replayed as a constant
	kindDirect                        // talent hit, incl. vape/melt and spread/aggravate
	kindDirectLunar                   // direct lunar hit (Enemy.calcDirectLunar)
	kindTransformative                // overload, swirl, EC, burning, superconduct, shatter
	kindPooled                        // lunar-charged / lunar-crystallize / stellar swirl
)

type hitScaling uint8

const (
	scaleATK hitScaling = iota
	scaleHP
	scaleDEF
	scaleEM
)

// contribution is one character's share of a pooled reaction.
type contribution struct {
	Actor                            int
	Lvl                              int
	EM, CR, CD, ReactBonus           float64
	BaseDmgBonus, FlatDmg, Elevation float64
}

// HitRecord is one distinct damage instance. Identical hits are merged in HitTable with a
// weight, so struct equality is the dedup key.
type HitRecord struct {
	Kind  hitKind
	Actor int

	// Scaling stat pieces (direct kinds): total = Base*(1+Pct) + Flat; EM scaling uses Flat.
	Scaling         hitScaling
	Base, Pct, Flat float64

	Mult, FlatDmg, BaseDmgBonus, DmgBonus float64

	CR, CD    float64 // CR is unclamped where recoverable, see recordCR
	EM        float64
	WeakPoint bool

	Amped      bool
	AmpMult    float64
	ReactBonus float64

	// Spread/aggravate: FlatDmg includes CatMult*CalcCatalyzeDmg(Lvl, CatEM).
	Catalyzed bool
	CatMult   float64
	CatEM     float64

	Lvl          int     // reaction level (transformative, catalyze)
	LunarTagMult float64 // direct lunar: 3 charged, 1.6 crystallize, 1 bloom

	Tag      attacks.AttackTag
	Contrib  [info.MaxChars]contribution
	NContrib int
	PooledS0 float64 // pooled score at record time, see pooledScore

	// Direct kinds: expected = K * modeled pre-crit damage * crit factor.
	// Frozen/transformative/pooled: Recorded is the expected damage at record time.
	K        float64
	Recorded float64
}

// HitStatsBuffer is one iteration's recorded hits.
type HitStatsBuffer struct {
	hits     map[HitRecord]int
	duration int
	base     [info.MaxChars]BaseStats
}

// BaseStats is a character's base ATK/HP/DEF (character + weapon), constant for a sim.
type BaseStats struct{ ATK, HP, DEF float64 }

type pooledKey struct {
	tag   attacks.AttackTag
	src   info.TargetKey
	frame int
}

// OptimizerHitStat records hits for replay. Use with NewHitTable(...).Add as the aggregator.
func OptimizerHitStat(c *core.Core) (CollectorCustomStats[HitStatsBuffer], error) {
	out := HitStatsBuffer{hits: make(map[HitRecord]int)}

	// Enemy.calc clamps the snapshot CR to [0,1] in place before OnEnemyDamage fires,
	// which would hide over-cap CR from replay. Remember the pre-clamp value at OnEnemyHit.
	// Attack mods applied between the two events are visible only in the clamped value.
	crAtHit := make(map[*info.AttackEvent]float64)
	c.Events.Subscribe(event.OnEnemyHit, func(args ...any) {
		atk := args[1].(*info.AttackEvent)
		crAtHit[atk] = atk.Snapshot.Stats[attributes.CR]
	}, "substat-opt-hit-cr")

	// Pooled reactions emit one event per contributor, then queue a single hit with the
	// same tag, source and frame. Keep the contributor events to pair with that hit; their
	// snapshots are read at damage time, after any pre-damage mods were applied.
	pending := make(map[pooledKey][]*info.AttackEvent)
	c.Events.Subscribe(event.OnSpecialReactionContrib, func(args ...any) {
		ae := args[1].(*info.AttackEvent)
		k := pooledKey{ae.Info.AttackTag, ae.Info.DamageSrc, ae.SourceFrame}
		pending[k] = append(pending[k], ae)
	}, "substat-opt-hit-pooled")

	c.Events.Subscribe(event.OnEnemyDamage, func(args ...any) {
		target := args[0].(info.Target)
		atk := args[1].(*info.AttackEvent)
		damage := args[2].(float64)
		crit := args[3].(bool)

		crHit, seen := crAtHit[atk]
		delete(crAtHit, atk)
		var contribs []*info.AttackEvent
		if reactable.PooledContributorMult(atk.Info.AttackTag) != nil {
			k := pooledKey{atk.Info.AttackTag, atk.Info.DamageSrc, atk.SourceFrame}
			contribs = pending[k]
			delete(pending, k)
		}
		if target.Type() != info.TargettableEnemy || damage <= 0 {
			return
		}
		out.hits[buildHitRecord(c, atk, damage, crit, recordCR(atk.Snapshot.Stats[attributes.CR], crHit, seen), contribs)]++
	}, "substat-opt-hit-log")

	return &out, nil
}

func (b HitStatsBuffer) Flush(c *core.Core) HitStatsBuffer {
	b.duration = c.F
	for i, char := range c.Player.Chars() {
		b.base[i] = BaseStats{char.BaseStats[attributes.BaseATK], char.BaseStats[attributes.BaseHP], char.BaseStats[attributes.BaseDEF]}
	}
	return b
}

// fixedReactBonus satisfies combat's reaction-bonus source with a recorded value.
type fixedReactBonus float64

func (f fixedReactBonus) ReactBonus(info.AttackInfo) float64 { return float64(f) }

func buildHitRecord(c *core.Core, atk *info.AttackEvent, damage float64, crit bool, cr float64, contribs []*info.AttackEvent) HitRecord {
	s := &atk.Snapshot.Stats
	h := HitRecord{
		Actor:     atk.Info.ActorIndex,
		Tag:       atk.Info.AttackTag,
		CR:        cr,
		CD:        s[attributes.CD],
		EM:        s[attributes.EM],
		WeakPoint: atk.Info.HitWeakPoint,
	}
	nonCrit := damage
	if crit && 1+h.CD > 0 {
		nonCrit /= 1 + h.CD
	}
	frozen := func() HitRecord {
		h.Kind = kindFrozen
		h.Recorded = nonCrit * h.critFactor(h.CR, h.CD)
		return h
	}
	char := c.Player.ByIndex(h.Actor)

	tag := atk.Info.AttackTag
	switch {
	case tag.IsLunarDirect():
		h.Kind = kindDirectLunar
		switch tag {
		case attacks.AttackTagDirectLunarCharged:
			h.LunarTagMult = 3
		case attacks.AttackTagDirectLunarCrystallize:
			h.LunarTagMult = 1.6
		default:
			h.LunarTagMult = 1
		}
	case tag > attacks.AttackTagNoneStat && tag <= attacks.AttackTagHyperbloom:
		// Built by combat.CalcReactionDmg: snapshot holds only level and the trigger's EM.
		if atk.Snapshot.CharLvl <= 0 {
			return frozen()
		}
		h.Kind = kindTransformative
		h.Lvl = atk.Snapshot.CharLvl
		h.ReactBonus = char.ReactBonus(atk.Info)
		h.Recorded = nonCrit * h.critFactor(h.CR, h.CD)
		return h
	case reactable.PooledContributorMult(tag) != nil:
		if len(contribs) == 0 || len(contribs) > info.MaxChars {
			return frozen()
		}
		h.Kind = kindPooled
		h.NContrib = len(contribs)
		for i, ae := range contribs {
			h.Contrib[i] = contribution{
				Actor:        ae.Info.ActorIndex,
				Lvl:          c.Player.ByIndex(ae.Info.ActorIndex).Base.Level,
				EM:           ae.Snapshot.Stats[attributes.EM],
				CR:           ae.Snapshot.Stats[attributes.CR],
				CD:           ae.Snapshot.Stats[attributes.CD],
				ReactBonus:   c.Player.ByIndex(ae.Info.ActorIndex).ReactBonus(ae.Info),
				BaseDmgBonus: ae.Info.BaseDmgBonus,
				FlatDmg:      ae.Info.FlatDmg,
				Elevation:    ae.Info.Elevation,
			}
		}
		// The hit's FlatDmg already contains each contributor's rolled crit, so the damage
		// itself is the (unbiased over many hits) recorded value; replay scales it.
		h.Recorded = damage
		h.PooledS0 = h.pooledScore(nil)
		if h.PooledS0 <= 0 {
			return frozen()
		}
		return h
	case tag > attacks.AttackTagNoneStat:
		return frozen() // e.g. direct stellar hits: not modeled yet
	default:
		h.Kind = kindDirect
		if st := attributes.EleToDmgP(atk.Info.Element); st > -1 {
			h.DmgBonus = s[st]
		}
		h.DmgBonus += s[attributes.DmgP]
		if atk.Info.Amped {
			h.Amped = true
			h.AmpMult = atk.Info.AmpMult
			h.ReactBonus = char.ReactBonus(atk.Info)
		}
		if atk.Info.Catalyzed {
			// TrySpread/TryAggravate read the trigger's live EM, not the snapshot.
			h.Catalyzed = true
			h.CatMult = 1.15
			if atk.Info.CatalyzedType == info.ReactionTypeSpread {
				h.CatMult = 1.25
			}
			h.CatEM = char.Stat(attributes.EM)
			h.Lvl = char.Base.Level
			h.ReactBonus = char.ReactBonus(atk.Info)
		}
	}

	switch {
	case atk.Info.UseHP:
		h.Scaling, h.Base, h.Pct, h.Flat = scaleHP, s[attributes.BaseHP], s[attributes.HPP], s[attributes.HP]
	case atk.Info.UseDef:
		h.Scaling, h.Base, h.Pct, h.Flat = scaleDEF, s[attributes.BaseDEF], s[attributes.DEFP], s[attributes.DEF]
	case atk.Info.UseEM:
		h.Scaling, h.Flat = scaleEM, s[attributes.EM]
	default:
		h.Scaling, h.Base, h.Pct, h.Flat = scaleATK, s[attributes.BaseATK], s[attributes.ATKP], s[attributes.ATK]
	}
	h.Mult = atk.Info.Mult
	h.FlatDmg = atk.Info.FlatDmg
	h.BaseDmgBonus = atk.Info.BaseDmgBonus

	var zero [attributes.EndStatType]float64
	modeled := h.preCritDamage(&zero)
	if modeled <= 0 {
		return frozen()
	}
	h.K = nonCrit / modeled
	return h
}

// recordCR recovers over-cap CR when the clamp hid it (the snapshot shows exactly 0 or 1).
func recordCR(clamped, atHit float64, seenHit bool) float64 {
	switch {
	case !seenHit:
		return clamped
	case clamped >= 1:
		return max(clamped, atHit)
	case clamped <= 0:
		return min(clamped, atHit)
	}
	return clamped
}

func (h *HitRecord) critFactor(cr, cd float64) float64 {
	if h.WeakPoint {
		return 1 + cd
	}
	return 1 + min(max(cr, 0), 1)*cd
}

// preCritDamage models a direct hit before crit, DEF, RES etc. with the actor's delta d.
func (h *HitRecord) preCritDamage(d *[attributes.EndStatType]float64) float64 {
	var a float64
	switch h.Scaling {
	case scaleATK:
		a = h.Base*(1+h.Pct+d[attributes.ATKP]) + h.Flat + d[attributes.ATK]
	case scaleHP:
		a = h.Base*(1+h.Pct+d[attributes.HPP]) + h.Flat + d[attributes.HP]
	case scaleDEF:
		a = h.Base*(1+h.Pct+d[attributes.DEFP]) + h.Flat + d[attributes.DEF]
	case scaleEM:
		a = h.Flat + d[attributes.EM]
	}
	em := h.EM + d[attributes.EM]

	if h.Kind == kindDirectLunar {
		// Enemy.calcDirectLunar: no DMG%, EM bonus 6EM/(2000+EM), flat added after.
		return h.Mult*a*(1+h.BaseDmgBonus)*h.LunarTagMult*(1+(6*em)/(2000+em)+h.ReactBonus) + h.FlatDmg
	}

	flat := h.FlatDmg
	if h.Catalyzed {
		rb := fixedReactBonus(h.ReactBonus)
		flat += h.CatMult * (combat.CalcCatalyzeDmg(h.Lvl, rb, info.AttackInfo{}, h.CatEM+d[attributes.EM]) -
			combat.CalcCatalyzeDmg(h.Lvl, rb, info.AttackInfo{}, h.CatEM))
	}
	dmg := (h.Mult*a*(1+h.BaseDmgBonus) + flat) * (1 + h.DmgBonus)
	if h.Amped {
		dmg *= h.AmpMult * (1 + (2.78*em)/(1400+em) + h.ReactBonus)
	}
	return dmg
}

// contribExpected is one pooled contributor's expected damage with its delta d (nil = none).
func (h *HitRecord) contribExpected(i int, d *[attributes.EndStatType]float64) float64 {
	ct := &h.Contrib[i]
	em, cr, cd := ct.EM, ct.CR, ct.CD
	if d != nil {
		em += d[attributes.EM]
		cr += d[attributes.CR]
		cd += d[attributes.CD]
	}
	ai := info.AttackInfo{AttackTag: h.Tag, BaseDmgBonus: ct.BaseDmgBonus, FlatDmg: ct.FlatDmg, Elevation: ct.Elevation}
	return combat.CalcSpecialReactionDmg(ct.Lvl, ct.ReactBonus, ai, em) * (1 + min(max(cr, 0), 1)*cd)
}

// pooledScore is the rank-weighted sum of contributions, best first, as in reactable.
func (h *HitRecord) pooledScore(deltas Deltas) float64 {
	var v [info.MaxChars]float64
	for i := range h.NContrib {
		var d *[attributes.EndStatType]float64
		if deltas != nil {
			d = &deltas[h.Contrib[i].Actor]
		}
		v[i] = h.contribExpected(i, d)
	}
	// insertion sort, descending (at most 4 elements)
	for i := 1; i < h.NContrib; i++ {
		for j := i; j > 0 && v[j] > v[j-1]; j-- {
			v[j], v[j-1] = v[j-1], v[j]
		}
	}
	w := reactable.PooledContributorMult(h.Tag)
	score := 0.0
	for i := range h.NContrib {
		score += w[i] * v[i]
	}
	return score
}

// Expected returns the hit's expected damage with every character's deltas applied.
func (h *HitRecord) Expected(deltas Deltas) float64 {
	switch h.Kind {
	case kindFrozen:
		return h.Recorded
	case kindTransformative:
		em := h.EM + deltas[h.Actor][attributes.EM]
		rb := fixedReactBonus(h.ReactBonus)
		now, _ := combat.CalcReactionDmg(h.Lvl, rb, info.AttackInfo{}, em)
		was, _ := combat.CalcReactionDmg(h.Lvl, rb, info.AttackInfo{}, h.EM)
		return h.Recorded * now / was
	case kindPooled:
		return h.Recorded * h.pooledScore(deltas) / h.PooledS0
	}
	d := &deltas[h.Actor]
	return h.K * h.preCritDamage(d) * h.critFactor(h.CR+d[attributes.CR], h.CD+d[attributes.CD])
}

type weightedHit struct {
	HitRecord
	// Weight converts one occurrence into DPS: count / (duration_s * iterations).
	Weight float64
}

// HitTable is the replay model built from one recording run.
type HitTable struct {
	hits []weightedHit
	// involving[i] lists the hits whose value depends on character i's substats.
	involving  [][]int
	merged     map[HitRecord]float64
	iterations int
	base       []BaseStats
}

func NewHitTable(charCount int) *HitTable {
	return &HitTable{
		involving: make([][]int, charCount),
		merged:    make(map[HitRecord]float64),
	}
}

// Add is the per-iteration aggregator passed to RunWithConfigCustomStats.
func (t *HitTable) Add(b HitStatsBuffer) {
	t.iterations++
	if t.base == nil {
		t.base = slices.Clone(b.base[:len(t.involving)])
	}
	seconds := float64(b.duration) / 60.0
	for h, n := range b.hits {
		t.merged[h] += float64(n) / seconds
	}
}

// Base returns character i's base ATK/HP/DEF.
func (t *HitTable) Base(i int) BaseStats { return t.base[i] }

// Flush finalizes weights after all iterations have been added.
func (t *HitTable) Flush() {
	for h, w := range t.merged {
		idx := len(t.hits)
		t.hits = append(t.hits, weightedHit{HitRecord: h, Weight: w / float64(t.iterations)})
		var seen [info.MaxChars]bool
		mark := func(c int) {
			if c >= 0 && c < len(t.involving) && !seen[c] {
				seen[c] = true
				t.involving[c] = append(t.involving[c], idx)
			}
		}
		if h.Kind == kindPooled {
			for i := range h.NContrib {
				mark(h.Contrib[i].Actor)
			}
		} else if h.Kind != kindFrozen {
			mark(h.Actor)
		}
	}
	t.merged = nil
}

func (t *HitTable) NewDeltas() Deltas { return make(Deltas, len(t.involving)) }

// TeamDps replays every hit.
func (t *HitTable) TeamDps(deltas Deltas) float64 {
	sum := 0.0
	for i := range t.hits {
		sum += t.hits[i].Weight * t.hits[i].Expected(deltas)
	}
	return sum
}

// InvolvingDps replays only the hits that depend on character idxChar. Comparing it
// across idxChar's candidate allocations ranks them exactly as TeamDps would.
func (t *HitTable) InvolvingDps(idxChar int, deltas Deltas) float64 {
	sum := 0.0
	for _, i := range t.involving[idxChar] {
		sum += t.hits[i].Weight * t.hits[i].Expected(deltas)
	}
	return sum
}

// Attribution splits recorded DPS by character (pooled hits by weighted contribution)
// and reports how much of each character's DPS replay holds constant.
func (t *HitTable) Attribution() (dps, frozen []float64) {
	n := len(t.involving)
	dps, frozen = make([]float64, n), make([]float64, n)
	deltas := t.NewDeltas()
	for i := range t.hits {
		h := &t.hits[i]
		v := h.Weight * h.Expected(deltas)
		if h.Kind == kindPooled {
			for j := range h.NContrib {
				if a := h.Contrib[j].Actor; a < n {
					// Share by unranked contribution; exact enough for reporting.
					dps[a] += v * h.contribExpected(j, nil) / h.sumContrib()
				}
			}
			continue
		}
		if h.Actor < 0 || h.Actor >= n {
			continue
		}
		dps[h.Actor] += v
		if h.Kind == kindFrozen {
			frozen[h.Actor] += v
		}
	}
	return dps, frozen
}

func (h *HitRecord) sumContrib() float64 {
	s := 0.0
	for j := range h.NContrib {
		s += h.contribExpected(j, nil)
	}
	return s
}

// Distinct returns how many distinct hits depend on a character (for logging).
func (t *HitTable) Distinct(idxChar int) int { return len(t.involving[idxChar]) }
