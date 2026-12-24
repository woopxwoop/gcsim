package core

// SpecialReactContribMult returns the rank weights (best contributor first) that
// QueueSpecialReactionAttack applies. Used by the substat optimizer to replay these reactions.
func SpecialReactContribMult() []float64 { return specialReactContribMult }
