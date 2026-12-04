# Source from Bash before running a chapter script.
base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for sub in shared paired_actions matched_cutin rolling_policy guarded_policy screened_progress ttc_baseline safety_rank seed_ablation joint_training visual_features visual_training visual_closed_loop; do
  export PYTHONPATH="$base/$sub${PYTHONPATH:+:$PYTHONPATH}"
done
unset base sub
