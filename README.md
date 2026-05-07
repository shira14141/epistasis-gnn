What problem does this solve?" — opens with the biological motivation before any code. Explains epistasis with two concrete examples (BRCA1+TP53 = more dangerous than sum; MLH1+MSH2 = redundant) so someone landing on the repo immediately understands why a GNN is needed at all.

Gene panel table — GitHub renders this as a visual table. Shows all 12 genes with their disease and pathway at a glance.

Architecture diagram — ASCII diagram that traces the full pipeline from raw DNA all the way to the ranked synergy output. Shows the GNN internals: GATConv layers, pathway pooling, MLP.

Key engineering decisions — 7 sections, each explaining a specific technical choice and why it exists biologically:

EdgeDropout — why without it the model ignores the graph
Pathway pooling — why global mean pool destroys biological signal
Bliss Independence — why the multiplicative formula is correct and additive is wrong
Zygosity feature — why Knudson's two-hit hypothesis needs its own input dimension
DNA entry point — what happens to a raw sequencing output
Monte Carlo couple calculator — how Mendelian segregation is simulated
Validation tables — the 10-pair gene validation (all PASS) and the full 16-patient suite in a readable table. P16 (LDLR+CFTR) gets its own paragraph because it demonstrates a different mechanism of negative synergy than the same-pathway cases.

Limitations — honest about what the model cannot do, which is important for any clinical/scientific project.
