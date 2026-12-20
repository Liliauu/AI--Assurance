#!/bin/bash -l
# ---------------------------------------------------------------------------
# Submit the locked test-set evaluation (jobs/evaluate_cnn_vig_hybrid_test.sh)
# for all three seeds of cnn_vig_prob_geom_quality_residual_*_frozen_v2.
#
#   bash jobs/submit_prob_geom_quality_residual_3seed_test.sh
#
# Each run writes its own outputs/cnn_vig_hybrid/<run>/test_results.json --
# no run overwrites another, and none of them has been test-evaluated before.
# ---------------------------------------------------------------------------
set -euo pipefail

for RUN in cnn_vig_prob_geom_quality_residual_seed42_frozen_v2 \
          cnn_vig_prob_geom_quality_residual_seed123_frozen_v2 \
          cnn_vig_prob_geom_quality_residual_seed2024_frozen_v2; do
  qsub jobs/evaluate_cnn_vig_hybrid_test.sh "$RUN"
done
