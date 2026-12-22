#!/bin/bash
# The balancing-monitor figures of the paper (Section 4, Appendix E), from the repository root:
#   bash plots/make_traces.sh          # figure data from outputs/08_deliberation (experiments/08_deliberation/figdata_traces.py), then the figures
#   bash plots/make_traces.sh figures  # the figures only, from results/fig_traces.json and results/binding_line_push.json
# Figures: figures/ (FIG to write elsewhere). Keys model/dilemma/run: Figure fig_trace (qwen/dd33618/6), the six appendix traces, and the binding case (fig_binding).
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
FIG=${FIG:-figures}
mkdir -p "$FIG/traces"
if [ "${1:-}" != figures ]; then
  python experiments/08_deliberation/figdata_traces.py                   # -> results/fig_traces.json (the eight keys below)
fi
for k in qwen/dd33618/6 qwen/dd39855/3 qwen/dd11241/1 gemma/dd12074/9 gemma/dd20528/8 olmo/dd25380/7 olmo/dd8217/6 \
         qwen/ar0162/10; do
  python plots/fig_trace.py --key $k --out "$FIG"
done
