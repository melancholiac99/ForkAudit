# Does top-decile protection leave input geometry room to change the head?

At both archived states, copying the largest 10% of nonzero coordinates across the entire head gives effectively the first-generation Grafting update. Its editable share of squared head momentum was about 7.25e-12 at Base and 3.04e-9 at update 26. Selecting the top decile separately in each row instead captures 89.50% and 87.49% of total energy. Selection scope matters because the head has a highly uneven distribution across vocabulary rows.

| Head update | Base step 1 gain | First-generation trajectory step 26 gain |
|---|---:|---:|
| Grafting | 0.001555698 | 0.001764586 |
| Full Gram | 0.004215189 | 0.001881597 |
| Cap-3 | 0.002247815 | 0.001796416 |
| Row-Graft | 0.002164558 | 0.001904691 |
| Hierarchical (within-row mask, rotate both groups) | 0.001949284 | 0.001909095 |
| Global mask, rotate both groups | 0.002164567 | 0.001904688 |
| Core-Protected (global mask, copy core) | 0.001555698 | 0.001764586 |

Gains are actual finite changes on the frozen native Top-16 A surrogate, at matched full-vocabulary forward KL within each state (2.42988e-5, 2.72922e-5). A larger value means greater objective improvement. Both evaluations use the same 32 archived independent questions, four evenly spaced response positions per question, equal question weights. They are conditional on one historical trajectory; the outcomes do not establish a ranking on AIME.

Hierarchical minus Row was −215.27 [−406.15, +5.91] and +4.40 [−25.49, +30.23], in millionths of objective improvement, at steps 1 and 26 respectively. These are paired 95% question bootstrap intervals, conditional on the KL scales. Relative point differences were −9.95% and +0.23%. On the same global mask, rotating within the core gave essentially Row, whereas copying its coordinates gave essentially Grafting. The mask-location control distinguishes the two design choices.

Keep the running Row-Graft trial. The specified global Core arm gives too little change to prioritize a separate task run on this evidence. The per-row Hierarchical arm changes the update but gives no consistently better transfer estimate than Row. Cap-3 remains an independent comparator. Raw paired values, doses and contrasts are in step1.json and step26.json. Run check.py with the experiment Python environment and CUDA_VISIBLE_DEVICES empty. test_core.py covers tie handling, empty rows, group norms and the zero-direction fallback. The experiment was generated from checkout 503dd4ae42ddd7c3c71a273ee3754f05f7102ca5 using the inputs in inputs.sha256.
