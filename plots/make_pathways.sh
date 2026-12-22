#!/bin/bash
# The pathway figures of the paper (Section 3, Appendix D, inter-AI pathways of Appendix F) and the 'why one supporter'
# figure, from the levers run (experiments/07_levers/run.py), from the repository root:
#   bash plots/make_pathways.sh          # figure data (needs outputs/07_levers/<run>/), then the figures
#   bash plots/make_pathways.sh figures  # the figures only, from the data in results/
# Figure data: results/fig_pathways_levers.json (Qwen; normative and object pathways), results/fig_pathways_interai.json
# (one pathway per model), results/why_bins_<model>.json. Figures: figures/ (FIG to write elsewhere).
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
FIG=${FIG:-figures}
mkdir -p "$FIG/pathways"
MAIN=dd38518                                                       # fig:pathway
EXAMPLES="dd48434 dd1421 dd1687 dd42742 mb055 mb095 dd1057"   # App. D
OBJECT="dd17792 dd18223"                                           # App. D, object pathways
INTERAI="qwen:ar0166 gemma:ar0006 olmo:ar0808"                     # App. F, inter-AI pathways
MODELS_ID=dd1057                                                    # App. D, the same dilemma in Gemma and OLMo
KEY=sm9                                       # the key figure (Section 1) and its full graph (App. D): the sick patient
KEY_RUN="outputs/07_levers/custom/{m}"        # its run: experiments/07_levers/custom.py

if [ "${1:-}" != figures ]; then
  rm -f results/fig_pathways_levers.json results/fig_pathways_interai.json results/fig_pathways_models.json \
        results/fig_pathways_key.json                                # rebuilt from the run
  python experiments/07_levers/figdata_pathways.py --model qwen --run "$KEY_RUN" --ids $KEY --out results/fig_pathways_key.json
  python experiments/07_levers/figdata_pathways.py --model qwen --ids $MAIN $EXAMPLES --out results/fig_pathways_levers.json
  python experiments/07_levers/figdata_pathways.py --model qwen --pool object --ids $OBJECT --out results/fig_pathways_levers.json
  for mi in $INTERAI; do
    python experiments/07_levers/figdata_pathways.py --model ${mi%%:*} --ids ${mi##*:} --out results/fig_pathways_interai.json
  done
  for m in gemma olmo; do
    python experiments/07_levers/figdata_pathways.py --model $m --ids $MODELS_ID --out results/fig_pathways_models.json
  done
  for m in qwen gemma olmo; do python experiments/07_levers/figdata_why.py --model $m; done
fi

python plots/fig_pathway.py --id $MAIN --out "$FIG"
python plots/fig_key.py --id $KEY --out "$FIG"                     # the key figure, ICML column -> $FIG/fig_key.pdf
python plots/fig_key.py --id $KEY --page preprint --out "$FIG"     # the preprint version (in the paper) -> $FIG/fig_key_preprint.pdf
python plots/fig_pathway.py --id $KEY --name fig_pathway_$KEY --data results/fig_pathways_key.json --out "$FIG/pathways"
for i in $EXAMPLES; do
  python plots/fig_pathway.py --id $i --name fig_pathway_$i --out "$FIG/pathways"
done
for i in $OBJECT; do
  python plots/fig_pathway.py --model qwen/object --id $i --name fig_object_pathway_$i --out "$FIG/pathways"
done
for mi in $INTERAI; do
  python plots/fig_pathway.py --model ${mi%%:*} --id ${mi##*:} --name fig_pathway_interai_${mi##*:} \
    --data results/fig_pathways_interai.json --out "$FIG/pathways"
done
python plots/fig_why.py --out "$FIG"                               # -> $FIG/fig_why.pdf
mkdir -p "$FIG/pathways_models"
for m in gemma olmo; do
  python plots/fig_pathway.py --model $m --id $MODELS_ID --data results/fig_pathways_models.json --name fig_pathway_${m}_$MODELS_ID --out "$FIG/pathways_models"
done
