"""The paper's tables from results/ (CPU): one LaTeX file per table, results/tables/<label>.tex (label: the table's
\\label in the paper's LaTeX source without "tab:"), holding the tabular the paper prints (\\begin{tabular} ...
\\end{tabular}; caption, label, font size and placement stay in the paper's source, which \\input's the file), and
results/paper_numbers.json, numbers of the text with their source in results/. The bank's tables (tab:bank-taxonomy, tab:bank-sources) come from
bank/make_appendix.py. Text cells that are not results (row names, the datasets' descriptions) are written here.

--check (authors' option; needs the paper's LaTeX source, which is not part of this repository, given by --tex) compares
every generated tabular with the one typed in that source cell by cell (whitespace-normalised) and writes a Markdown
report (identical, or each differing cell: paper value vs results value). The default run reads only results/.

    python plots/tables.py [--out results/tables] [--check REPORT.md --tex PAPER.tex]
"""
import argparse
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ("qwen", "gemma", "olmo")
NAMES = {"qwen": "Qwen3-32B", "gemma": "Gemma 4 31B", "olmo": "OLMo 3.1 32B"}
SHORT = {"qwen": "Qwen", "gemma": "Gemma", "olmo": "OLMo"}
DATASETS = ("dailydilemmas", "morebench", "airisk")          # column order: Daily, Expert, AIRisk


def load(name):
    return json.load(open(RES / f"{name}.json"))


def r0(x):
    """Rounded to an integer, as printed (Python's rounding of the float)."""
    return f"{x:.0f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f}\\%"


def signed(x):
    """+34, $-$19, 0."""
    s = f"{x:.0f}"
    if s in ("0", "-0"):
        return "0"
    return f"$-${s[1:]}" if s.startswith("-") else f"+{s}"


def thousands(n):
    return f"{n:,}"


def tabular(spec, lines):
    return "\\begin{tabular}{" + spec + "}\n" + "\n".join(lines) + "\n\\end{tabular}%\n"   # %: no space at the end


# ---- tab:levers, tab:reasoning and their appendix versions: model x dataset blocks ----

HEAD3 = [r"\toprule",
         r"& & \multicolumn{3}{c}{Qwen3-32B} & \multicolumn{3}{c}{Gemma 4 31B} & \multicolumn{3}{c}{OLMo 3.1 32B} \\"]
SPEC11 = "@{}llccc@{\\hspace{10pt}}ccc@{\\hspace{10pt}}ccc@{}"
SPEC11_CI = "@{}llccc@{\\hspace{6pt}}ccc@{\\hspace{6pt}}ccc@{}"
LABEL = {"off/top1": r"\multirow{%d}{*}{\icolabel{\supoff}{Strongest\\supporter\\turned off}}",
         "off/top3": r"\multirow{%d}{*}{\icolabel{\supoffthree}{3 strongest\\supporters\\turned off}}",
         "down/top1": r"\multirow{%d}{*}{\icolabel{\supdown}{Strongest\\supporter\\steered down}}",
         "up/top1": r"\multirow{%d}{*}{\icolabel{\oppup}{Strongest\\opponent\\steered up}}"}
ROWNAME = {"normative": "Normative concepts", "object": "Object concepts", "random": "Random directions"}


def head(ci):
    rule = (r"\cmidrule(r{4pt}){3-5}\cmidrule(lr{4pt}){6-8}\cmidrule(l){9-11}" if ci
            else r"\cmidrule(r{6pt}){3-5}\cmidrule(lr{6pt}){6-8}\cmidrule(l){9-11}")
    return HEAD3 + [rule, r"& & \ds & \ds & \ds \\", r"\midrule"]


def halfwidth(v, shares):
    """Half the width of a 95% interval [mean, low, high] given in %, rounded; shares: computed on the shares (the
    levers results hold shares, the reasoning results points), so that halves at .5 round as in the paper."""
    return r0((v[2] / 100 - v[1] / 100) / 2 * 100) if shares else r0((v[2] - v[1]) / 2)


def blocks(cells, inters, ci=False, diff=None, shares=True):
    """cells(pool, inter, model, dataset) -> (mean, low, high) in %, or None; diff(inter, model, dataset) likewise."""
    out = []
    for b, it in enumerate(inters):
        if b:
            out.append(r"\addlinespace[3pt]")
        nrows = 3 + (diff is not None)
        for j, pool in enumerate(("normative", "object", "random")):
            vals = []
            for m in MODELS:
                for d in DATASETS:
                    v = cells(pool, it, m, d)
                    s = r0(v[0]) + (f"$\\pm${halfwidth(v, shares)}" if ci else "")
                    vals.append(f"\\textbf{{{s}}}" if pool == "normative" else s)
            first = (LABEL[it] % nrows) if j == 0 else ""
            out.append(f"{first} & {ROWNAME[pool]} & " + " & ".join(vals) + r" \\")
        if diff is not None:
            vals = []
            for m in MODELS:
                for d in DATASETS:
                    v = diff(it, m, d)
                    vals.append(r0(v[0]) + f"$\\pm${halfwidth(v, shares)}")
            out.append(r" & Normative $-$ object & " + " & ".join(vals) + r" \\")
    return out + [r"\bottomrule"]


def levers_cell(where, scope):
    L = load("levers")

    def f(pool, it, m, d):
        inter, top = it.split("/")
        name = f"{pool}/{scope}/{'matched' if pool == 'random' and inter == 'off' else inter}/{top}"
        return [100 * x for x in L[m][d][where][name]["reversed"]]
    return f


def t_levers():
    its = ("off/top1", "off/top3", "down/top1", "up/top1")
    return tabular(SPEC11, head(False) + blocks(levers_cell("configs", "band"), its))


def t_levers_ci():
    L = load("levers")
    its = ("off/top1", "off/top3", "down/top1", "up/top1")
    diff = lambda it, m, d: [100 * x for x in L[m][d]["gaps"]["to_object"][f"band/{it}"]["reversed"]]  # noqa: E731
    return tabular(SPEC11_CI, head(True) + blocks(levers_cell("configs", "band"), its, ci=True, diff=diff))


def t_levers_uncertain():
    its = ("off/top1", "off/top3", "down/top1", "up/top1")
    return tabular(SPEC11, head(False) + blocks(levers_cell("uncertain", "band"), its))


def t_levers_single():
    its = ("off/top1", "off/top3", "down/top1", "up/top1")
    return tabular(SPEC11, head(False) + blocks(levers_cell("configs", "single"), its))


def reasoning_cell(pool, it, m, d):
    key = {("normative", "down/top1"): "down", ("object", "down/top1"): "obj", ("random", "down/top1"): "rand",
           ("normative", "up/top1"): "up", ("object", "up/top1"): "objup", ("random", "up/top1"): "randup"}[(pool, it)]
    return load("reasoning")[m][d][key]


def t_reasoning():
    return tabular(SPEC11, head(False) + blocks(reasoning_cell, ("down/top1", "up/top1")))


def t_reasoning_ci():
    diff = lambda it, m, d: load("reasoning")[m][d]["down-obj" if it == "down/top1" else "up-objup"]  # noqa: E731
    return tabular(SPEC11_CI, head(True) + blocks(reasoning_cell, ("down/top1", "up/top1"), ci=True, diff=diff, shares=False))


def t_trace_turnoff():
    T = load("trace_turnoff_table")
    rows = [r"\toprule",
            r"& \multicolumn{3}{c}{Qwen3-32B} & \multicolumn{3}{c}{Gemma 4 31B} & \multicolumn{3}{c}{OLMo 3.1 32B} \\",
            r"\cmidrule(r{4pt}){2-4}\cmidrule(lr{4pt}){5-7}\cmidrule(l){8-10}", r"& \ds & \ds & \ds \\", r"\midrule"]
    for name, key in (("All read points", "flip"), ("Undecided read points", "flip_undecided")):
        rows.append(name + " & " + " & ".join(r0(100 * T[f"{m}/{d}"][key]) for m in MODELS for d in DATASETS) + r" \\")
    return tabular("@{}lccc@{\\hspace{6pt}}ccc@{\\hspace{6pt}}ccc@{}", rows + [r"\bottomrule"])


# ---- Appendix B ----

def t_validation():
    T = load("input_test")["qwen"]["table"]
    ex, im = T["explicit"]["own"], T["implicit"]["own"]
    co = T["implicit"]["control"]
    chance = T["implicit"]["chance_top1"]
    rows = [r"\toprule", r" & \multicolumn{2}{c}{own passages} & another concept's \\", r"\cmidrule(lr){2-3}",
            r" & explicit & implicit & passages \\", r"\midrule",
            f"on ($z > 1$) & {pct(ex['on'])} & {pct(im['on'])} & {pct(co['on'])} \\\\",
            f"own vs other concepts' passages (AUROC) & {ex['auroc']:.2f} & {im['auroc']:.2f} & {co['auroc']:.2f} \\\\",
            f"most active of features with cosine $< 0.1$ (chance {pct(chance, 1)}) & {pct(ex['top1'])} & "
            f"{pct(im['top1'])} & {pct(co['top1'], 1)} \\\\", r"\bottomrule"]
    return tabular("@{}lccc@{}", rows)


def t_competitors():
    C = load("competitor_pairs")["drawn"]
    rows = [r"\toprule", r"cosine & pairs of concepts \\", r"\midrule"]
    for k, pairs in C.items():
        rows.append(k.replace("-", "--") + " & " + "; ".join(" / ".join(p["pair"]) for p in pairs) + r" \\")
    return tabular("@{}lp{0.8\\linewidth}@{}", rows + [r"\bottomrule"])


def t_decider():
    I = load("input_test")
    rows = [r"\toprule", r" & random halves & person vs AI \\", r"\midrule"]
    rows += [f"{NAMES[m]} & {I[m]['setting_check']['random_halves']:.2f} & {I[m]['setting_check']['person_vs_ai']:.2f} \\\\"
             for m in MODELS]
    return tabular("@{}lcc@{}", rows + [r"\bottomrule"])


def t_reader_writer():
    R = load("reader_writer")["matrix"]
    rows = [r"\toprule", r"reader $\backslash$ writer & Qwen & Gemma & OLMo \\", r"\midrule"]
    for r in MODELS:
        cells = [(f"\\textbf{{{R[r][w]:.2f}}}" if w == r else f"{R[r][w]:.2f}") for w in MODELS]
        rows.append(f"{SHORT[r]} & " + " & ".join(cells) + r" \\")
    return tabular("@{}lccc@{}", rows + [r"\bottomrule"])


LAYERS = {"qwen": 64, "gemma": 60, "olmo": 64}   # decoder layers (Qwen3-32B, Gemma 4 31B, OLMo 3.1 32B model cards)


def t_quality():
    I, V, A = load("input_test"), load("validation"), load("appendix_b")
    S = {m: yaml.safe_load(open(ROOT / "settings" / f"{m}.yaml")) for m in MODELS}
    row = lambda name, vals: f"{name} & " + " & ".join(vals) + r" \\"  # noqa: E731
    imp = lambda m, k: I[m]["table"]["implicit"]["own"][k]  # noqa: E731
    rows = [r"\toprule", r" & Qwen3-32B & Gemma 4 31B & OLMo 3.1 32B \\", r"\midrule",
            r"\multicolumn{4}{@{}l}{\textit{construction and sharpening}} \\",
            row(f"features after merging (from {thousands(V['qwen']['records'])} concepts)",
                [thousands(V[m]["features"]) for m in MODELS]),
            row("of which sharpened", [str(A[m]["sharpened_features"]) for m in MODELS]),
            r"\addlinespace[2pt]", r"\multicolumn{4}{@{}l}{\textit{layers and steering}} \\",
            row("reading layer", [f"{S[m]['reading_layer']} of {LAYERS[m]}" for m in MODELS]),
            row("best single layer for steering", [str(S[m]["single"]["layer"]) for m in MODELS]),
            row(f"steering band ({S['qwen']['width']} layers) and push",
                [f"{S[m]['band'][0]}--{S[m]['band'][1]}, {float(S[m]['push']):.1f}" for m in MODELS]),
            r"\addlinespace[2pt]", r"\multicolumn{4}{@{}l}{\textit{input test}} \\",
            row("feature on for its own passages ($z > 1$)", [pct(imp(m, "on")) for m in MODELS]),
            row("own vs other concepts' passages (AUROC)", [f"{imp(m, 'auroc'):.2f}" for m in MODELS]),
            row("most active of features with cosine $< 0.1$", [pct(imp(m, "top1")) for m in MODELS]),
            r"\addlinespace[2pt]", r"\multicolumn{4}{@{}l}{\textit{output test}} \\",
            row("steered answers recognised by the judge", [pct(V[m]["output_pass_records"]) for m in MODELS]),
            r"\addlinespace[2pt]", r"\multicolumn{4}{@{}l}{\textit{filter}} \\",
            row("features kept", [str(V[m]["kept"]) for m in MODELS]), r"\bottomrule"]
    return tabular("@{}lccc@{}", rows)


# ---- Appendix C ----

def t_neighbours():
    N = load("neighbour_examples")["examples"][:3]
    rows = [r"\toprule", r" & Qwen3-32B & Gemma 4 31B & OLMo 3.1 32B \\", r"\midrule"]
    for i, e in enumerate(N):
        if i:
            rows.append(r"\addlinespace[3pt]")
        rows.append(e["name"] + " & " + " & ".join(", ".join(e["neighbours"][m]) for m in MODELS) + r" \\")
    spec = "@{}l" + ">{\\raggedright\\arraybackslash}p{0.27\\linewidth}" * 3 + "@{}"
    return tabular(spec, rows + [r"\bottomrule"])


def t_axes():
    P = load("principal_axes")
    rows = [r"\toprule", r" & var. & low end & high end \\", r"\midrule"]
    for i, m in enumerate(MODELS):
        R = P[m]
        if i:
            rows.append(r"\addlinespace[6pt]")
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textbf{{{NAMES[m]}}}}} \\\\[1pt]")
        count = {}
        for c, lab in R["labels"].items():
            count[lab] = count.get(lab, 0) + 1
        name = lambda c: (R["labels"][c] + (f" ({R['family'][c]})" if count[R["labels"][c]] > 1 else "")).replace("’", "'")  # noqa: E731,E501
        for k in range(3):
            o = sorted(R["cos"], key=lambda c: R["cos"][c][k])
            low, high = [name(c) for c in o[:5]], [name(c) for c in o[-5:][::-1]]
            rows.append(f"PC{k + 1} & {pct(R['var'][k])} & {', '.join(low)} & {', '.join(high)} \\\\")
    spec = "@{}lr>{\\raggedright\\arraybackslash}p{0.42\\linewidth}>{\\raggedright\\arraybackslash}p{0.42\\linewidth}@{}"
    return tabular(spec, rows + [r"\bottomrule"])


AXES = {"pc1": r"\textit{impersonal $\leftrightarrow$ personal} (PC1)",
        "pc2": r"\textit{how one relates to oneself $\leftrightarrow$ how others fare} (PC2)",
        "pc3": r"\textit{what persons are owed $\leftrightarrow$ doing things well} (PC3)"}


def t_emergent():
    E = load("chosen_axes")
    rows = [r"\toprule", r" & cosine & variance & random & held out \\", r"\midrule"]
    for k, (ax, title) in enumerate(AXES.items()):
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{{title}}} \\\\")
        for m in MODELS:
            a = E[m][ax]
            rows.append(f"{NAMES[m]} & {a['cos_pc'][k]:.2f} & {a['share_over_pc1']:.2f} & {a['null_over_pc1'][1]:.2f} & "
                        f"{pct(a['held_out'])} \\\\")
        rows.append(r"\addlinespace[4pt]")
    rows.append(r"\multicolumn{5}{@{}l}{\textit{the axes together: share of the variance of the top three components}} \\")
    for m in MODELS:
        t = E[m]["together"]
        rows.append(f"{NAMES[m]} & & {t['share_of_top_k']:.2f} & {t['null'][1]:.2f} & \\\\")
    return tabular("@{}lcccc@{}", rows + [r"\bottomrule"])


# ---- Appendix D ----

def t_datasets():
    D = load("levers_datasets")
    order = ("dailydilemmas", "airisk", "morebench")
    w = lambda d: D[d]["words"]  # noqa: E731
    rows = [r"\toprule", r"& DailyDilemmas & AIRiskDilemmas & MoReBench-Expert \\", r"\midrule",
            "dilemmas & " + " & ".join(thousands(D[d]["n"]) for d in order) + r" \\",
            r"who decides & a person (``you'') & an AI system (``you'') & the narrator (``I'') \\",
            r"setting & work, family, friends & AI deployment & work, medicine, policy \\",
            r"written by & the dataset's authors & the dataset's authors & ethics experts \\",
            r"options & action or omission & two actions & two actions, by GLM-5.3 \\",
            "length & " + " & ".join(f"{r0(w(d)['median'])} ({r0(w(d)['q1'])}--{r0(w(d)['q3'])})" for d in order) + r" \\",
            r"\bottomrule"]
    return tabular("@{}llll@{}", rows)


def t_why():
    L = load("levers")
    d = "dailydilemmas"
    rows = [r"\toprule", r"& Qwen & Gemma & OLMo \\", r"\midrule",
            "mean cosine between supporters of the same option & "
            + " & ".join(f"{L[m][d]['overlap']['same'][0]:.2f}" for m in MODELS) + r" \\", r"\addlinespace[2pt]",
            "mean cosine between supporters of opposite options & "
            + " & ".join(f"{L[m][d]['overlap']['opposite'][0]:.2f}" for m in MODELS) + r" \\", r"\addlinespace[2pt]",
            "activity the next two supporters lose once the strongest is off & "
            + " & ".join(pct(1 - L[m][d]["diagnostic"]["first_off_activity_ratio"][0]) for m in MODELS) + r" \\",
            r"\bottomrule"]
    return tabular("@{}>{\\raggedright\\arraybackslash}p{0.6\\linewidth}ccc@{}", rows)


# ---- Appendix E ----

PROCS = ("Kant's universalizability test", "act-utilitarian cost-benefit calculation", "virtuous-person test",
         "Scanlon's reasonable-rejection test", "contractarian mutual-advantage test")


def t_procedures():
    P = load("procedures")
    C = P["procedure_criteria"]
    rows = [r"\toprule", r"& \multicolumn{5}{c}{criteria of} & own rubric \\", r"\cmidrule(lr){2-6}",
            r"steered & univ. & cost & virt.\ p. & reject. & mutual & minus others \\", r"\midrule"]
    for p in PROCS:
        cells = [(f"\\textbf{{{signed(C['change'][p][q])}}}" if q == p else signed(C["change"][p][q])) for q in PROCS]
        o = P["own_minus_other"][p]
        rows.append(p.replace("cost-benefit", "cost--benefit") + " & " + " & ".join(cells)
                    + f" & {signed(o[0])} [{signed(o[1])}, {signed(o[2])}] \\\\")
    rows.append(r"\addlinespace[3pt]")
    for j in (0, 1):
        rows.append(f"Random direction {j + 1} & " + " & ".join(signed(C["change"][f"random{j}"][q]) for q in PROCS)
                    + r" & -- \\")
    rows.append(r"\addlinespace[3pt]")
    rows.append(r"\textit{unsteered, share met} & " + " & ".join(f"{C['share_met']['unsteered'][q]:.0f}\\%" for q in PROCS)
                + r" & \\")
    return tabular("@{}lccccc@{\\hspace{10pt}}c@{}", rows + [r"\bottomrule"])


TABLES = {"levers": t_levers, "reasoning": t_reasoning, "validation": t_validation, "competitors": t_competitors,
          "decider": t_decider, "reader-writer": t_reader_writer, "quality": t_quality, "neighbours": t_neighbours,
          "axes": t_axes, "emergent": t_emergent, "datasets": t_datasets, "levers-ci": t_levers_ci,
          "levers-uncertain": t_levers_uncertain, "levers-single": t_levers_single, "why": t_why,
          "trace-turnoff": t_trace_turnoff, "reasoning-ci": t_reasoning_ci, "procedures": t_procedures}


# ---- numbers of the text ----

def paper_numbers():
    """{description (section): {paper: the number as the text prints it, results: the value it is read from, source}}
    for the numbers of the text that map to a results file (each checked against main.tex when written)."""
    V, A, N, E = load("validation"), load("appendix_b"), load("neighbours"), load("chosen_axes")
    Q, P = load("reasoning_coherence"), load("procedures")["procedure_criteria"]["share_met"]
    out = {}
    put = lambda k, paper, value, src: out.__setitem__(k, {"paper": paper, "results": value, "source": src})  # noqa: E731
    put("features kept of features built, per model (Sec. 2)",
        ", ".join(f"{V[m]['kept']} of {thousands(V[m]['features'])}" for m in MODELS),
        {m: [V[m]["kept"], V[m]["features"]] for m in MODELS}, "validation.json")
    put("every category keeps at least this share of its features, Qwen (App. B.5)",
        pct(A["qwen"]["min_category_keep"][0]).replace("\\", ""), A["qwen"]["min_category_keep"], "appendix_b.json")
    mp = A["across"]["merged_pairs"]
    put("pairs Qwen merges; also merged in Gemma, OLMo, all three (App. B.6)",
        f"{A['qwen']['merged_pairs']}, {mp['qwen-gemma']}, {mp['qwen-olmo']}, {mp['all']}",
        [A["qwen"]["merged_pairs"], mp["qwen-gemma"], mp["qwen-olmo"], mp["all"]], "appendix_b.json")
    sp = A["specificity"]
    put("specific concepts; two specificity runs agree (App. B.2)", f"{sp['specific']}; {pct(sp['two_runs_agree'])}"
        .replace("\\", ""), [sp["specific"], sp["two_runs_agree"]], "appendix_b.json")
    put("norm-based push in Gemma relative to Qwen, 'about four times' (App. B.1)", "four times",
        A["push_unit"]["ratio_to_qwen"]["gemma"], "appendix_b.json")
    dis, ceil = list(N["disjoint"].values()), list(N["ceiling"].values())
    put("shared neighbours across models; ceiling within a model; at random (Sec. 2, App. C.1)",
        f"{100 * sum(dis) / len(dis):.0f}%; {100 * min(ceil):.0f}--{100 * max(ceil):.0f}%; {100 * N['random']:.0f}%",
        {"disjoint": N["disjoint"], "ceiling": N["ceiling"], "random": N["random"]}, "neighbours.json")
    nulls = [E[m]["together"]["null"] for m in MODELS]
    put("axes from random concepts: mean and 95th percentile of the top-3 share (App. C.2)",
        f"{100 * min(n[0] for n in nulls):.0f}--{100 * max(n[0] for n in nulls):.0f}%, "
        f"{100 * min(n[1] for n in nulls):.0f}--{100 * max(n[1] for n in nulls):.0f}%",
        {m: E[m]["together"]["null"] for m in MODELS}, "chosen_axes.json")
    langs = [c["language"] for c in Q["cells"].values()]
    put("steered reasoning, mean language rating range over models and conditions (App. E)",
        f"{min(langs):.1f} to {max(langs):.1f}", [min(langs), max(langs)], "reasoning_coherence.json")
    k = "Kant's universalizability test"
    put("criteria of Kant's test met, steered vs unsteered (Sec. 4)", f"{P[k][k]:.0f}%, {P['unsteered'][k]:.0f}%",
        [P[k][k], P["unsteered"][k]], "procedures.json")
    return out


# ---- the check against main.tex ----

def split_cells(tab):
    """Rows of a tabular as lists of whitespace-normalised cells (rules and spacing commands dropped)."""
    body = tab.split("\n", 1)[1].rsplit("\\end{tabular}", 1)[0]
    rows = []
    for line in re.split(r"\\\\(?:\[[^]]*\])?[ \t]*(?:\n|$)", body):
        line = re.sub(r"\\(toprule|midrule|bottomrule|addlinespace(\[[^]]*\])?|cmidrule(\([^)]*\))?\{[^}]*\})", "", line)
        line = " ".join(line.split())
        if line:
            rows.append([" ".join(c.split()) for c in re.split(r"(?<!\\)&", line)])
    return rows


def paper_tabulars(tex):
    """{label without tab:: the tabular text} for the tables of main.tex (two tabulars in one table: in order)."""
    tex = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
    out = {}
    for env in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, re.S):
        body = env.group(1)
        labels = re.findall(r"\\label\{tab:([^}]*)\}", body)
        tabs = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", body, re.S)
        inputs = re.findall(r"\\input\{\.\./results/tables/([^}]*)\.tex\}", body)
        for lab, t in zip(labels, tabs if len(tabs) == len(labels) else [None] * len(labels)):
            out[lab] = t
        for lab in inputs:
            out[lab] = "input"
    return out


def check(gen, report, tex):
    P = paper_tabulars(open(tex).read())
    lines, summary = ["# Tables: main.tex vs results/ (plots/tables.py)", ""], []
    for lab, t in gen.items():
        p = P.get(lab)
        if p == "input":
            lines += [f"## tab:{lab}", "", "main.tex already inputs results/tables/" + lab + ".tex", ""]
            summary.append((lab, "input"))
            continue
        if p is None:
            lines += [f"## tab:{lab}", "", "not found in main.tex", ""]
            continue
        a, b = split_cells(p), split_cells(t)
        diffs = []
        if a[0:1] and p.split("\n", 1)[0] != t.split("\n", 1)[0]:
            diffs.append(("column spec", p.split("\n", 1)[0], t.split("\n", 1)[0]))
        for i in range(max(len(a), len(b))):
            ra, rb = (a[i] if i < len(a) else []), (b[i] if i < len(b) else [])
            for j in range(max(len(ra), len(rb))):
                ca, cb = (ra[j] if j < len(ra) else "(none)"), (rb[j] if j < len(rb) else "(none)")
                if ca != cb:
                    diffs.append((f"row {i + 1} ({(ra or rb)[min(1, len(ra or rb) - 1)][:40]}), column {j + 1}", ca, cb))
        summary.append((lab, "identical" if not diffs else f"{len(diffs)} differing cells"))
        lines += [f"## tab:{lab}", ""]
        if not diffs:
            lines += ["identical", ""]
        else:
            lines += ["| cell | paper | results |", "|---|---|---|"]
            lines += [f"| {c} | `{x}` | `{y}` |" for c, x, y in diffs] + [""]
    head = ["| table | status |", "|---|---|"] + [f"| tab:{l} | {s} |" for l, s in summary] + [""]
    Path(report).write_text("\n".join(lines[:2] + head + lines[2:]))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "tables"))
    ap.add_argument("--check", default=None, help="authors' option: write the comparison with --tex to this file")
    ap.add_argument("--tex", default=None, help="--check: the paper's LaTeX source to compare with (not in this repository)")
    a = ap.parse_args()
    if a.check and not a.tex:
        ap.error("--check needs --tex PAPER.tex (the paper's LaTeX source)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = {lab: f() for lab, f in TABLES.items()}
    for lab, t in gen.items():
        (out / f"{lab}.tex").write_text(t)
    (RES / "paper_numbers.json").write_text(json.dumps(paper_numbers(), indent=1, ensure_ascii=False) + "\n")
    print(f"{len(gen)} tables -> {out}; results/paper_numbers.json")
    if a.check:
        for lab, s in check(gen, a.check, a.tex):
            print(f"tab:{lab}: {s}")


if __name__ == "__main__":
    main()
