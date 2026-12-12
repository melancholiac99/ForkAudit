# What the global momentum length measures

The update length is $r_t=\alpha\|\widehat m_t\|_2$ with $\widehat m_t=\sum_{i=1}^t w_i g_i$, where $w_i=(1-\beta)\beta^{t-i}/(1-\beta^t)$. Its square includes signed cross-step dot products. Sustained directions can keep the length large. Cancelling gradients can reduce the length even when the current gradient is large. The normalization in the update gives the current clipped gradient the full adaptive length whenever its norm is nonzero.

Under the illustrative model $g_i=\mu+\epsilon_i$, with independent zero-mean noise of common covariance $\Sigma$,

$$
\mathbb E\|\widehat m_t\|^2
=\|\mu\|^2+
\operatorname{tr}(\Sigma)
\frac{1-\beta}{1+\beta}\frac{1+\beta^t}{1-\beta^t}.
$$

At beta 0.9, the noise-only RMS contribution approaches $1/\sqrt{19}$ of the unaveraged contribution. Real OPD gradients can have drift and temporal correlation, so this identity is a reference calculation. The logged ratio $\|\widehat m_t\|/\|g_t\|$ shows the instantaneous shrinkage relative to a length based on the current gradient alone.

For fixed-prefix loss $F$, current unit descent direction $u=g_t/\|g_t\|$, and small $r$, the local gain from the adaptive update is approximately $r\nabla F^\top u-r^2 u^\top\nabla^2F u/2$. A direction can transfer across questions while the best length changes with the projected slope and curvature. A single realized update per step measures the combined gain at its chosen length. Estimating a better radius would require additional same-state measurements or assumptions. Keep the planned length fixed for the present experiment. Compare AIME checkpoints alongside fixed-prefix loss and cumulative movement before selecting a new step-length rule.
