#!/bin/bash
# Put IG_Bridge into a RoboDojo checkout: the policy (a copy of demo_policy with our deploy.py), the ig_voice task and
# its config, and an env config that also reports the camera matrices.
#   bash tools/robodojo/install.sh /path/to/RoboDojo
set -euo pipefail
RD=${1:?RoboDojo root}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P=$RD/XPolicyLab/policy
rm -rf "$P/IG_Bridge" && cp -r "$P/demo_policy" "$P/IG_Bridge" && rm -rf "$P/IG_Bridge/__pycache__"
sed -i "s/^policy_name: demo_policy/policy_name: IG_Bridge/" "$P/IG_Bridge/deploy.yml"
cp "$HERE/ig_bridge_deploy.py" "$P/IG_Bridge/deploy.py"
cp "$HERE/ig_voice_task.py" "$RD/task/RoboDojo/tasks/ig_voice.py"
cp "$HERE/ig_voice.yml" "$RD/task/RoboDojo/config/ig_voice.yml"
sed -e "s/intrinsic_matrix: false/intrinsic_matrix: true/; s/extrinsic_matrix: false/extrinsic_matrix: true/" "$RD/env_cfg/arx_x5.yml" > "$RD/env_cfg/arx_x5_ig.yml"
echo "IG_Bridge installed in $RD"
