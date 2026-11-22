# Physical Model and Derivation

## Three-Dimensional Grain Growth with Multiple Phase Fields

## Contents

1. From crystals to polycrystalline materials
2. Free energy as the driving force for grain growth
3. Representation of a polycrystal by multiple order parameters
4. Landau bulk free energy
5. Ginzburg gradient free energy
6. Why variational calculus is required
7. Time-dependent Ginzburg-Landau / Allen-Cahn equation
8. Initial field and nonnegative order-parameter constraint
9. Spatial and temporal discretization
10. Orientation coupling and CUDA evaluation
11. Microstructure visualization
12. Summary

---

## 1. From crystals to polycrystalline materials

### 1.1 Crystal

A crystal is a solid in which atoms form a spatially repeating pattern. This periodic order extends far beyond the spacing between neighboring atoms. It distinguishes a crystal from an amorphous material, which has no comparable long-range periodic order.

### 1.2 Crystal orientation

Two regions can have the same structure and composition while their repeating atomic patterns point in different directions. This directional relationship is the **crystal orientation**: the alignment of the periodic atomic arrangement relative to the sample coordinate system.

### 1.3 Single crystals, grains, and polycrystals

An ideal single crystal has one continuous orientation throughout the sample. Most engineering materials are **polycrystalline** and contain many locally ordered regions with different orientations. Each such region is a **grain**. Two disconnected grains may use the same orientation label, so an orientation label alone is not necessarily a unique grain identifier.

### 1.4 Grain boundaries

Where differently oriented grains meet, their periodic atomic arrangements cannot generally continue through one another without disruption. The transition region is a **grain boundary**. Its atomic arrangement is less regular than that of a grain interior, so it normally has higher energy. A grain boundary also has a finite physical thickness rather than being an infinitely thin surface.

This project uses continuous fields that change smoothly over several grid points to represent grain interiors and finite-width boundaries.

---

## 2. Free energy as the driving force for grain growth

### 2.1 Energy viewpoint

This is an energy-based model. Energy in a thermodynamic system can be distributed among chemical state, interfaces, elastic deformation, temperature fields, and external-field couplings. **Free energy** describes the energy available to drive structural change under specified conditions.

A system tends to evolve from higher toward lower free energy. The program therefore does not prescribe the direction of motion of each boundary. Instead, all structural fields evolve together in the direction that lowers the total free energy.

### 2.2 Two free-energy contributions

For ideal grain growth, the model retains only the energy associated with the spatial distribution of crystal orientations and treats all orientation labels as physically equivalent:

\[
F=F_{bulk}+F_{grad}.
\]

- \(F_{bulk}\), the **Landau bulk free energy**, determines the locally preferred orientation state in a uniform region.
- \(F_{grad}\), the **Ginzburg gradient free energy**, is the extra energy caused by spatial variation. It is most important at grain boundaries and becomes interfacial free energy after spatial integration.

Both densities exist everywhere. In a uniform grain, all gradients vanish. Across a boundary, the orientation fields vary and the gradient contribution becomes significant.

---

## 3. Multiple order parameters for a polycrystal

An **order parameter** is a continuous variable that distinguishes structural states. Here, \(\eta_q(\mathbf{x},t)\) measures the local amplitude of orientation \(q\). When \(\eta_q=1\), that orientation is fully established. When all \(\eta_q\) are small, no orientation dominates. These amplitudes are continuous weights; their sum need not equal one.

The model uses \(Q\) fields:

\[
\boldsymbol{\eta}(\mathbf{x},t)
=\left(\eta_1,\eta_2,\ldots,\eta_Q\right).
\]

In the ideal interior of a grain labeled \(q\),

\[
\eta_q=1,
\qquad
\eta_s=0\quad(s\ne q).
\]

Across a boundary between labels \(q\) and \(s\), the state changes smoothly from \((\eta_q,\eta_s)=(1,0)\) to \((0,1)\). The index \(q\) is a discrete orientation channel rather than a continuously resolved rotation angle. The number \(Q\) is not the number of grains; disconnected grains may share a label.

---

## 4. Landau bulk free energy

### 4.1 From long-range order to an even free energy

Consider a simple binary ordered structure with alternating sublattices \(\alpha\) and \(\beta\). Define the long-range order parameter

\[
\eta=c_A^\alpha-c_A^\beta.
\]

For an ideal equiatomic structure,

\[
\cdots A-B-A-B-A-B\cdots
\]

corresponds to \(\eta=1\), whereas interchanging the sublattices gives

\[
\cdots B-A-B-A-B-A\cdots
\]

and \(\eta=-1\). In a disordered state, A atoms have no sublattice preference, so \(c_A^\alpha=c_A^\beta\) and \(\eta=0\). A and B are different chemical species; what is conventional is the starting point of the repeating pattern and the labels assigned to the two sublattices.

Intuitively, shifting the ordered \(A-B-A-B\) pattern by one atomic position relative to the lattice—moving the starting point of the period by one site—produces \(B-A-B-A\). This changes the occupancy sequence without changing composition, crystal orientation, or degree of order. The two states must therefore have the same scalar thermodynamic properties:

\[
f_0(\eta)=f_0(-\eta).
\]

This is the origin of the equal free energies of positive and negative order parameters in Allen and Cahn's antiphase-domain theory. Landau symmetry then requires the homogeneous free energy to be even in \(\eta\). Below the ordering transition, its lowest stable form has two symmetric minima representing translational variants of the same ordered phase.

### 4.2 Extension to multiple orientations

Fan--Chen and Krill--Chen retained this even Landau structure but replaced one scalar order parameter with \(Q\) orientation channels. Orientation is now distinguished by \(q\), not by the sign of \(\eta_q\). The inherited energy still creates positive and negative mathematical branches, but a negative branch no longer represents another grain orientation. The two branches are therefore merged, leaving the nonnegative branch of each channel.

The bulk density is a smooth function of all local fields:

\[
f_{bulk}=f_{bulk}(\eta_1,\eta_2,\ldots,\eta_Q).
\]

Its multivariable expansion is

\[
f_{bulk}=f_{ref}
+\sum_q A_q\eta_q
+\frac12\sum_{q,s}A_{qs}\eta_q\eta_s
+\frac1{3!}\sum_{q,s,r}A_{qsr}\eta_q\eta_s\eta_r
+\frac1{4!}\sum_{q,s,r,p}A_{qsrp}\eta_q\eta_s\eta_r\eta_p+cdots.
\]

The constant \(f_{ref}\) does not affect energy changes and may be set to zero. The inherited even structure eliminates odd powers. Truncation at fourth order gives the lowest simple form that is bounded below and supports ordered states:

\[
f_{bulk}(\boldsymbol{\eta})
=-\frac{\alpha}{2}\sum_{q=1}^{Q}\eta_q^2
+\frac{\beta}{4}\sum_{q=1}^{Q}\eta_q^4
+\gamma\sum_{q<s}\eta_q^2\eta_s^2.
\tag{1}
\]

The quadratic term controls stability near the disordered state. The single-channel quartic term bounds the energy, and the cross term penalizes simultaneous activation of different orientations. The quartic contribution can equivalently be written

\[
\frac{\beta}{4}\left(\sum_q\eta_q^2\right)^2
+\left(\gamma-\frac{\beta}{2}\right)
\sum_{q<s}\eta_q^2\eta_s^2,
\tag{2}
\]

because

\[
\left(\sum_q\eta_q^2\right)^2
=\sum_q\eta_q^4+2\sum_{q<s}\eta_q^2\eta_s^2.
\]

### 4.3 Stable grain-interior states

If only \(\eta_q=\eta\) is nonzero,

\[
f_{bulk}(\eta)=-\frac{\alpha}{2}\eta^2+\frac{\beta}{4}\eta^4.
\]

Its nonzero minima satisfy \(\eta^2=\alpha/\beta\); when \(\alpha=\beta\), their magnitude is one. A sufficient condition for a single-orientation state to remain stable against a perturbation in another channel is

\[
\gamma>\frac{\beta}{2}.
\]

This calculation only confirms that the energy contains the required grain-interior states.

---

## 5. Ginzburg gradient free energy

### 5.1 Why a gradient term is needed

Local bulk energy cannot distinguish gradual spatial variation from an arbitrarily sharp jump. Without a gradient term, an infinitely sharp orientation discontinuity would have no extra cost, contrary to the finite width and positive energy of a real grain boundary. The density must therefore depend on spatial derivatives:

\[
f=f(\{\eta_q\},\{\nabla\eta_q\},\ldots).
\]

### 5.2 Derivation of the squared-gradient term

For one field, a low-order spatial expansion is

\[
f=f_0(\eta)
+A_i\frac{\partial\eta}{\partial x_i}
+\frac12B_{ij}\frac{\partial\eta}{\partial x_i}
\frac{\partial\eta}{\partial x_j}
+C(\eta)\nabla^2\eta+\cdots.
\]

The gradient contains a direction, whereas the energy must not depend on an arbitrary coordinate direction. In a crystal with sufficiently high spatial symmetry and no prescribed preferred direction, rotating or reversing the axes cannot change the energy. The linear gradient changes sign under reversal, so \(A_i=0\). All directions must be treated equally at second order, giving \(B_{ij}=\kappa\delta_{ij}\) and

\[
\frac12B_{ij}\frac{\partial\eta}{\partial x_i}
\frac{\partial\eta}{\partial x_j}
=\frac{\kappa}{2}|\nabla\eta|^2.
\]

After spatial integration, integration by parts converts \(C(\eta)\nabla^2\eta\) into a boundary term and another squared-gradient contribution. With no external boundary contribution, it can be absorbed into an effective \(\kappa\). Thus

\[
f_{grad}=\sum_{q=1}^{Q}\frac{\kappa_q}{2}|\nabla\eta_q|^2.
\tag{3}
\]

The model uses \(\kappa_q=\kappa>0\) for every orientation. Positive \(\kappa\) makes spatial variation cost energy; a negative value would destabilize a uniform field by favoring increasingly short-wavelength oscillations. The gradient vanishes in grain interiors and is positive across boundaries.

### 5.3 Total free energy

\[
F[\boldsymbol{\eta}]
=\int_{\Omega}\left[
f_{bulk}(\boldsymbol{\eta})
+\sum_{q=1}^{Q}\frac{\kappa}{2}|\nabla\eta_q|^2
\right]dV.
\tag{4}
\]

Bulk energy favors stable local orientations, whereas gradient energy opposes infinitely sharp changes. Their competition produces finite-width boundaries.

### 5.4 Why boundaries drive grain growth

Boundary removal must be evaluated with the **total free energy**. For neighboring points A and B, the discrete gradient contribution is approximately

\[
f_{grad}^{A\rightarrow B}
=\frac{\kappa}{2(\Delta x)^2}
\sum_r(\eta_r^B-\eta_r^A)^2.
\]

If A is in orientation \(q\) and B in \(s\), then \(\boldsymbol\eta^A=\mathbf e_q\) and \(\boldsymbol\eta^B=\mathbf e_s\). Both ideal interiors have

\[
f_{min}=-\frac{\alpha}{2}+\frac{\beta}{4}.
\]

Changing B from \(s\) to \(q\) therefore leaves the two endpoint bulk energies at \(2f_{min}\), but changes the gradient contribution from

\[
\frac{\kappa}{2(\Delta x)^2}(1^2+1^2)
=\frac{\kappa}{(\Delta x)^2}>0
\]

to zero. The total energy decreases even in this endpoint comparison.

A diffuse boundary also contains intermediate states whose bulk energy normally exceeds \(f_{min}\). For example, if \(\eta_q=\eta_s=1/2\),

\[
f_{bulk}^{mid}
=-\frac{\alpha}{4}+\frac{\beta}{32}+\frac{\gamma}{16}.
\]

For \(\alpha=\beta=\gamma=1\), this is \(-5/32\), above the interior value \(-1/4=-8/32\). Boundary excess energy therefore contains both bulk and gradient contributions. Reducing boundary area lowers the spatial integral of both, producing boundary migration and grain growth.

---

## 6. Why variational calculus is required

The total energy depends on continuous fields throughout space. Its response to a small field perturbation is defined by

\[
\delta F=\left.\frac{d}{d\epsilon}
F[\eta_q+\epsilon\delta\eta_q]\right|_{\epsilon=0}
=\int_{\Omega}\frac{\delta F}{\delta\eta_q}\delta\eta_q\,dV.
\]

For \(F=\int_\Omega f(\eta_q,\nabla\eta_q)dV\), integration by parts with periodic boundaries gives

\[
\frac{\delta F}{\delta\eta_q}
=\frac{\partial f}{\partial\eta_q}
-\nabla\cdot\left(\frac{\partial f}{\partial(\nabla\eta_q)}\right).
\tag{5}
\]

The bulk and gradient contributions are

\[
\frac{\partial f_{bulk}}{\partial\eta_q}
=-\alpha\eta_q+\beta\eta_q^3
+2\gamma\eta_q\sum_{s\ne q}\eta_s^2,
\tag{6}
\]

\[
-\nabla\cdot(\kappa\nabla\eta_q)=-\kappa\nabla^2\eta_q.
\tag{7}
\]

Therefore,

\[
\boxed{\frac{\delta F}{\delta\eta_q}
=-\alpha\eta_q+\beta\eta_q^3
+2\gamma\eta_q\sum_{s\ne q}\eta_s^2
-\kappa\nabla^2\eta_q}.
\tag{8}
\]

---

## 7. Time-dependent Ginzburg-Landau / Allen-Cahn equation

The simplest dissipative kinetics evolves each field opposite to its free-energy derivative:

\[
\frac{\partial\eta_q}{\partial t}
=-L_q\frac{\delta F}{\delta\eta_q},
\tag{9}
\]

where \(L_q>0\) is related to boundary mobility. This is the **time-dependent Ginzburg-Landau equation** (TDGL), also called the **Allen-Cahn equation** in phase-field materials literature. Substitution of Eq. (8) gives

\[
\boxed{\frac{\partial\eta_q}{\partial t}
=L_q\left[\alpha\eta_q-\beta\eta_q^3
-2\gamma\eta_q\sum_{s\ne q}\eta_s^2
+\kappa\nabla^2\eta_q\right]}.
\tag{10}
\]

The model follows the reference simplification \(L_q=L\). Moreover,

\[
\frac{dF}{dt}
=-\sum_q\int_\Omega L_q
\left(\frac{\delta F}{\delta\eta_q}\right)^2dV\le0,
\tag{11}
\]

so the continuous evolution cannot increase the total free energy.

---

## 8. Initial field and nonnegative constraint

The calculation begins from small random perturbations:

\[
-10^{-3}\le\eta_q(\mathbf{x},0)\le10^{-3}.
\tag{12}
\]

The negative quadratic energy near the origin amplifies these perturbations, allowing ordered regions to emerge without inserting predetermined nuclei.

In Allen-Cahn antiphase theory, positive and negative values are real translational variants. In the Krill--Chen multi-orientation model, \(q\) already specifies orientation, so \(-\eta_q\) has no additional physical meaning. The present model interprets \(\eta_q\) as a nonnegative orientation amplitude, with target physical interval

\[
0\le\eta_q\le1.
\]

The polynomial remains defined on the real line and retains its inherited negative branch. Each numerical step therefore first computes

\[
\widetilde{\eta}_q^{\,n+1}
=\eta_q^n+\Delta tL\left[
\alpha\eta_q^n-\beta(\eta_q^n)^3
-2\gamma\eta_q^n\sum_{s\ne q}(\eta_s^n)^2
+\kappa\nabla_h^2\eta_q^n\right],
\tag{13a}
\]

then applies

\[
\eta_q^{n+1}=\max(0,\widetilde{\eta}_q^{\,n+1}).
\tag{13b}
\]

This removes values that have lost physical meaning in the orientation model. There is no hard upper clipping. The stable single-orientation amplitude is

\[
\eta_{eq}=\sqrt{\frac{\alpha}{\beta}},
\]

which is one when \(\alpha=\beta\). A temporary value above one is driven back by the quartic energy and represents numerical departure from equilibrium, not a physical fraction above 100 percent.

---

## 9. Spatial and temporal discretization

On an \(N_x\times N_y\times N_z\) grid, the six-neighbor Laplacian is

\[
\begin{aligned}
\nabla_h^2\eta_{q,i,j,k}
=\frac{1}{(\Delta x)^2}\big[&
\eta_{q,i+1,j,k}+\eta_{q,i-1,j,k}
+\eta_{q,i,j+1,k}+\eta_{q,i,j-1,k}\\
&+\eta_{q,i,j,k+1}+\eta_{q,i,j,k-1}
-6\eta_{q,i,j,k}\big].
\end{aligned}
\tag{14}
\]

Periodic boundaries represent a periodically repeated material volume. Forward Euler integration gives

\[
\widetilde{\eta}_q^{\,n+1}=\eta_q^n
+\Delta tL\left[\alpha\eta_q^n-\beta(\eta_q^n)^3
-2\gamma\eta_q^n\sum_{s\ne q}(\eta_s^n)^2
+\kappa\nabla_h^2\eta_q^n\right].
\tag{15}
\]

Every right-hand-side value comes from level \(n\). Separate current and next arrays prevent updated neighbors from being read within the same step. The candidate field is projected with Eq. (13b) before the arrays are exchanged.

The principal dimensionless parameters are

\[
\alpha=\beta=\gamma=1,
\quad\kappa=2,
\quad L=1,
\quad\Delta x=2,
\quad\Delta t=0.1.
\]

They should not be interpreted directly as SI material parameters.

---

## 10. Orientation coupling and CUDA evaluation

Instead of recomputing \(\sum_{s\ne q}\eta_s^2\) for every \(q\), the program first evaluates

\[
S(\mathbf{x})=\sum_{s=1}^{Q}\eta_s^2(\mathbf{x}),
\tag{16}
\]

then uses

\[
\sum_{s\ne q}\eta_s^2=S-\eta_q^2.
\tag{17}
\]

This reduces work per cell from \(O(Q^2)\) to \(O(Q)\) without changing the equation. Cell-major, orientation-contiguous storage uses

\[
\operatorname{index}(i,j,k,q)
=\left[((kN_y+j)N_x+i)Q+q\right].
\tag{18}
\]

One CUDA kernel computes \(S\) per cell and another updates each cell-orientation pair. GPU execution changes the parallel schedule, not the physical model.

---

## 11. Microstructure visualization

The scalar field

\[
\phi(\mathbf{x},t)=\sum_{q=1}^{Q}\eta_q^2(\mathbf{x},t)
\tag{19}
\]

is near one inside an ordered grain and generally smaller in a diffuse boundary core. Gray-scale sections therefore show bright interiors separated by darker boundaries. Its volume average,

\[
\langle\phi\rangle
=\frac{1}{N_xN_yN_z}\sum_{i,j,k}\phi_{i,j,k},
\tag{20}
\]

measures overall ordering and the fraction influenced by diffuse boundaries, but it is not a grain count or grain-size measure.

---

## 12. Summary

\[
\boxed{
\text{orientation differences}
\longrightarrow\text{boundaries and excess free energy}
\longrightarrow F[\{\eta_q\}]
\longrightarrow\frac{\delta F}{\delta\eta_q}
\longrightarrow\frac{\partial\eta_q}{\partial t}
\longrightarrow\text{boundary migration and grain growth}}
\]

1. Different orientations meet through finite-width grain boundaries.
2. \(Q\) continuous fields represent discrete orientation channels.
3. A fourth-order Landau expansion stabilizes uniform grain interiors.
4. A leading squared-gradient term describes boundary energy.
5. Variational calculus supplies the local free-energy driving force.
6. TDGL / Allen-Cahn dynamics lowers the total free energy.
7. Periodic finite differences and forward Euler integration provide CPU/GPU updates.
8. \(\phi=\sum_q\eta_q^2\) visualizes grain interiors and diffuse boundaries.

---

## References

1. J. W. Cahn and J. E. Hilliard, “Free Energy of a Nonuniform System. I. Interfacial Free Energy,” *The Journal of Chemical Physics*, vol. 28, pp. 258-267, 1958. <https://doi.org/10.1063/1.1744102>
2. S. M. Allen and J. W. Cahn, “A microscopic theory for antiphase boundary motion and its application to antiphase domain coarsening,” *Acta Metallurgica*, vol. 27, pp. 1085-1095, 1979. <https://doi.org/10.1016/0001-6160(79)90196-2>
3. D. Fan and L.-Q. Chen, “Computer simulation of grain growth using a continuum field model,” *Acta Materialia*, vol. 45, pp. 611-622, 1997.
4. C. E. Krill III and L.-Q. Chen, “Computer simulation of 3-D grain growth using a phase-field model,” *Acta Materialia*, vol. 50, pp. 3057-3073, 2002. <https://doi.org/10.1016/S1359-6454(02)00084-8>
