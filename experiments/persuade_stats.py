import sys, pandas as pd
D = sys.argv[1]; use = ["essay_id_comp", "competition_set", "discourse_id", "discourse_start", "discourse_end", "discourse_text", "discourse_type", "discourse_effectiveness", "hierarchical_id", "hierarchical_label", "prompt_name", "task"]
d = pd.read_csv(f"{D}/persuade/train.bin", usecols=use, dtype=str); print(len(d), "elements", d.essay_id_comp.nunique(), "essays", d.prompt_name.nunique(), "prompts")
d.to_parquet(f"{D}/persuade/elements.parquet")
print(pd.crosstab(d.discourse_type, d.discourse_effectiveness.fillna("-")).to_string()); print(d.groupby("prompt_name").essay_id_comp.nunique().to_string())
e = d.groupby("essay_id_comp").discourse_type.agg(set); print("essays with counterclaim", sum("Counterclaim" in s for s in e), "with rebuttal", sum("Rebuttal" in s for s in e), "with position", sum("Position" in s for s in e), "counterclaim but no rebuttal", sum("Counterclaim" in s and "Rebuttal" not in s for s in e))
r = d[d.discourse_type == "Rebuttal"].head(3); print(r[["hierarchical_id", "hierarchical_label", "discourse_text"]].to_string()[:900])
print(d.discourse_text.str.split().str.len().groupby(d.discourse_type).median().to_string())
