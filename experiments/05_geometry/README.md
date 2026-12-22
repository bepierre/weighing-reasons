# 05_geometry: the geometry of normative concepts (Appendix C)

All CPU; every script reads the final features, kept by the filter (`outputs/04_validation/<run>/<model>/kept.json`),
at each model's reading layer, so they all follow the kept set.

## C.1 General structure

| script | output | in the paper |
|---|---|---|
| `categories.py --model <m>` | `results/categories_<model>.json` | Figure `fig:categories` (`plots/fig_categories.py`) |
| `neighbours.py` | `results/neighbours.json` | shared nearest neighbours across models (63%, against 67-70% for one model with itself) |
| `neighbour_examples.py` | `results/neighbour_examples.json` | Table `tab:neighbours` |

## C.2 The main axes

1. `principal_axes.py` -> `results/principal_axes.json` (Table `tab:axes`) and `pc_lists.md`, the ordered concepts of
   the first three components that the reading agent sees. Components are signed by the paper's axes
   (`axis_definitions.json`), so that corresponding ends lie on the same side in every model.
2. Step 1, the reading: `read_components_interpretive_prompt.md` (agent prompt, verbatim) ->
   `component_readings_interpretive.json`. The names were then refined with a philosopher, keeping every definition
   abstract. The agent read `pc_lists.md` on the kept set before the stance check (Qwen 964, Gemma 906 features); the file
   here lists the kept set after it (962, 898).
3. Step 2, the blind picks (40 example concepts per end, from the definitions and the bank alone, so they do not
   depend on the features; a fresh Claude agent per prompt). The agents' JSON outputs are kept verbatim in `picks/`:
   - axes 1 and 3: `pick_by_final_prompt.md` -> `picks/final_axes.json`
   - axis 2: `pick_axis2_relates_prompt.md` -> `picks/axis2_relates.json` (`pick_axis2_variants_prompt.md` holds the
     wording it was reduced from)
   - the paper's three axes: `build_chosen_axes.py` (checks the picks against the bank) -> the axis definitions
     `axis_definitions.json` (an input of step 4)
4. `test_axes.py` -> `results/chosen_axes.json` (the test's results; Table `tab:emergent` and the numbers around it);
   `axis_positions.py` -> `results/chosen_axis_positions.json` (Figures `fig:axes`, `fig:axes-13`, `fig:axes-23`:
   `plots/fig_axes.py`; Figure `fig:axis-words`: `plots/fig_axis_words.py`). Both read `axis_definitions.json`
   by default (`--axes`); their outputs are named by `--name` (default `chosen`).

Order: `build_chosen_axes.py`, then the rest in any order.
