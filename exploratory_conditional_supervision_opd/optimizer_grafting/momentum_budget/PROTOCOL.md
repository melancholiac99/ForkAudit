Step 25 of the original short-trajectory Grafting run, Base-prefix fusion panel.
Preserve m, decoupled decay, pre-update weights, frozen supports and objective.
Replace Adam-derived logical tensor lengths by lengths proportional to ||m_b||,
holding the total pre-decay adaptive L2 norm fixed. No per-tensor renormalization
of the global arm. Recheck finite FP32 Grafting gains against the published values.
Primary statistic: global minus Grafting per-question gain, paired two-sided
bootstrap over 32 questions, 10000 draws, seed 42. Report realized displacements
and avoid interpreting an interval containing zero as evidence of equivalence.

Base follow-up after observing the step-25 result. Same 32 fixed prompts, archived
step-1 pre/post states, bias conventions, FP32 finite objective, bootstrap and checks.
Report separately. An upper paired 95% bound below zero is evidence of a Base
disadvantage; an interval crossing zero is inconclusive, not equivalence. A possible
10-step pilot would freeze the global learning-rate scalar on bias-corrected momentum
at the Base-calibrated value, rather than recomputing an Adam norm at later steps.

Base passed the predeclared gate. Ten on-policy updates from the original
short-response Base condition (2048, 64 x 1, four ranks). Use only FP32
first-moment EMA with native beta1 and clipping, fixed Base-calibrated alpha
on bias-corrected m, and unchanged decoupled decay. Archive step 10, report
actual displacement; success is not inferred from the frozen surrogate.

Exploratory module follow-up after inspection of frozen projections. At step25 hold
each tensor's momentum direction and total squared adaptive norm fixed. Code bits
are (MLP share of total squared radius, MLP-internal relative lengths, non-MLP
relative lengths); 0=Grafting, 1=global momentum. Compare 100 and 010 to 000,
011 and 101 to 111, paired on the same 32 questions. 011 restores the high MLP
share on the global scaffold. 101 restores only MLP-internal relative lengths.
Use real finite-step forwards; contrasts are exploratory, not independent confirmation.
