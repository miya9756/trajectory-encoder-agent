#!/usr/bin/env bash
# Regrows data/ from the public GrowFields repository.
#
#   GROWFIELDS=/path/to/growfields  tools/grow_garden.sh            # as shipped: 9000 steps
#   GROWFIELDS=/path/to/growfields  STEPS=50000 tools/grow_garden.sh  # the paper's schedule
#
# Run it with the growfields environment active (torch, pytorch3d, plant-shape-analysis,
# plyfile). TrackPlant3D v2 downloads itself on the first run. Each plant is one run of
# configs/per_organ/shared_continuous.yaml with only n_steps changed, followed by the
# repository's own dense interpolation; export_garden.py then packs the PLYs for the page.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GROWFIELDS="${GROWFIELDS:?set GROWFIELDS to a checkout of github.com/Joaquin-Gajardo/growfields}"
STEPS="${STEPS:-9000}"
N_INTERP="${N_INTERP:-2}"
OUT="${OUT:-$HERE/../data}"
# the eight test-split plants of the paper (configs/datasets/TrackPlant3D/data_splits.json)
PLANTS=(${PLANTS:-maize_control_plant2 maize_control_plant3 sorghum_control_plant2 sorghum_highlight_plant2
        tobacco_control_plant1 tobacco_shade_plant3 tomato1_heat_plant3 tomato1_shade_plant1})

cd "$GROWFIELDS"
INTERP="results/garden_interp"
for seq in "${PLANTS[@]}"; do
  if [ ! -f "results/garden/$seq/sequences/$seq/results.json" ]; then
    python train_per_organ.py --config configs/per_organ/shared_continuous.yaml \
      --sequences "$seq" --points_split_dir configs/datasets/TrackPlant3D/point_splits --seed 42 \
      --experiment_dir "results/garden/$seq" \
      default_model.n_steps="$STEPS" default_model.log_interval=500 \
      output.save_plots=false output.save_normals=false
  fi
  PYTHONPATH=. python scripts/generate_interpolation.py --results_dir "results/garden/$seq" \
    --n_interp "$N_INTERP" --output_dir "$INTERP"
done

python - "$STEPS" "$N_INTERP" "$(git rev-parse --short HEAD)" > "$INTERP/extra.json" <<'PY'
import json, sys
print(json.dumps({"_garden": {"n_steps": int(sys.argv[1]), "n_interp": int(sys.argv[2]),
                              "growfields_commit": sys.argv[3], "seed": 42,
                              "config": "configs/per_organ/shared_continuous.yaml"}}))
PY
python "$HERE/export_garden.py" "$INTERP" "$OUT" "$N_INTERP" "$INTERP/extra.json"
