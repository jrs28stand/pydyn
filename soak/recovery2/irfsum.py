"""Summary of data/pilot_irf.csv (or a given file): whole-path error of each fit's impulse responses, by shock."""
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/pilot_irf.csv")
d = d[d.variant.isin(["base", "from-e"])]
g = d.groupby(["model", "method", "variant", "shock"]).path_error.median().unstack("shock")
print((100 * g).round(0).to_string())
