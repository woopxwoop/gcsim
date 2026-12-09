package optimization

import (
	"errors"
	"log"
	"os"
	"strings"

	"go.uber.org/zap"

	"github.com/genshinsim/gcsim/pkg/gcs/ast"
	"github.com/genshinsim/gcsim/pkg/gcs/parser"
	"github.com/genshinsim/gcsim/pkg/simulator"
)

// Additional runtime option to optimize substats according to KQM standards
func RunSubstatOptim(simopt simulator.Options, verbose bool, additionalOptions string) {
	// Each optimizer run should not be saving anything out for the GZIP
	simopt.GZIPResult = false

	optionsMap := map[string]float64{
		"total_liquid_substats": 20,
		"indiv_liquid_cap":      10,
		"fixed_substats_count":  2,
		"verbose":               0,
		"fine_tune":             1,
		"show_substat_scalars":  1,
		// 0 = prune only (default). 1 = gradient rebalance of over-stacked liquid after the DMG prune.
		"rebalance": 0,
		// ER fine-tune swap test: 0 = legacy, 1 = paired sequential test (opt_paired.go).
		"er_paired": 1,
		// Paired ER swaps are taken only when the gain clears this many standard errors.
		"er_accept_z": 1,
		// 1 = experimental hit-replay DMG optimizer instead of the finite-difference prune.
		"replay": 0,
		// 1 = log replay-predicted vs real per-substat DPS changes (diagnostic, slow).
		"replay_diag": 0,
	}

	if verbose {
		optionsMap["verbose"] = 1
	}

	// Parse and set all special sim options
	var sugarLog *zap.SugaredLogger
	if additionalOptions != "" {
		optionsMap, err := parseOptimizerCfg(additionalOptions, optionsMap)
		sugarLog = newLogger(optionsMap["verbose"] == 1)
		if err != nil {
			sugarLog.Panic(err.Error())
		}
	} else {
		sugarLog = newLogger(optionsMap["verbose"] == 1)
	}

	// Parse config
	cfg, err := simulator.ReadConfig(simopt.ConfigPath)
	if err != nil {
		sugarLog.Error(err)
		os.Exit(1)
	}

	clean, err := removeSubstatLines(cfg)
	if errors.Is(err, errInvalidStats) {
		sugarLog.Panic("Error: Could not identify valid main artifact stat rows for all characters based on flower HP values.\n5* flowers must have 4780 HP, and 4* flowers must have 3571 HP.")
		os.Exit(1)
	}

	if err != nil {
		sugarLog.Warn(err.Error())
	}

	file := ast.NewFile()
	parser := parser.New(file, clean)
	simcfg, gcsl, err := parser.Parse()
	if err != nil {
		log.Println(err)
		os.Exit(1)
	}

	optimizer := NewSubstatOptimizer(optionsMap, sugarLog, verbose)
	optimizer.Run(file, cfg, simopt, simcfg, gcsl)
	output := optimizer.PrettyPrint(clean, optimizer.details)

	// Sticks optimized substat string into config and output
	if simopt.ResultSaveToPath != "" {
		output = strings.TrimSpace(output) + "\n"
		// try creating file to write to
		err = os.WriteFile(simopt.ResultSaveToPath, []byte(output), 0o644)
		if err != nil {
			log.Panic(err)
		}
		sugarLog.Infof("Saved to the following location: %v", simopt.ResultSaveToPath)
	}
}
