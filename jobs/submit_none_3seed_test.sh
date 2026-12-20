#!/bin/bash -l
# ---------------------------------------------------------------------------
# Submit the locked test-set evaluation (jobs/evaluate_cnn_vig_hybrid_test.sh)
# for all three seeds of the mask-agnostic (none) CNN-anchored residual run.
#
#   bash jobs/submit_none_3seed_test.sh
#
# NOTE the seed42 directory does not follow the same "_frozen_v2" pattern as
# the other two seeds (it is "_layer4frozen_v2") -- confirmed against the
# actual ls output, not assumed.
#
# Each run writes its own outputs/cnn_vig_hybrid/<run>/test_results.json --
# none of them has been test-evaluated before.
# ---------------------------------------------------------------------------
set -euo pipefail

for RUN in cnn_vig_none_seed42_layer4frozen_v2 \
          cnn_vig_none_seed123_frozen_v2 \
          cnn_vig_none_seed2024_frozen_v2; do
  qsub jobs/evaluate_cnn_vig_hybrid_test.sh "$RUN"
done
