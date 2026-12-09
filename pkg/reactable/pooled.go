package reactable

import "github.com/genshinsim/gcsim/pkg/core/attacks"

// PooledContributorMult returns the rank weights applied to each character's contribution
// for reactions whose damage pools every contributor (best contributor first), or nil for
// any other attack tag. Used by the substat optimizer to replay these reactions.
func PooledContributorMult(tag attacks.AttackTag) []float64 {
	switch tag {
	case attacks.AttackTagReactionLunarCharge:
		return lcContributorMult
	case attacks.AttackTagReactionLunarCrystallize:
		return lcrContributorMult
	case attacks.AttackTagReactionStellarSwirl:
		return sswContributorMult
	}
	return nil
}
