Step 25 of the original short-trajectory Grafting run, Base-prefix fusion panel.
Preserve m, decoupled decay, pre-update weights, frozen supports and objective.
Replace Adam-derived logical tensor lengths by lengths proportional to ||m_b||,
holding the total pre-decay adaptive L2 norm fixed. No per-tensor renormalization
of the global arm. Recheck finite FP32 Grafting gains against the published values.
Primary statistic: global minus Grafting per-question gain, paired two-sided
bootstrap over 32 questions, 10000 draws, seed 42. Report realized displacements
and avoid interpreting an interval containing zero as evidence of equivalence.
