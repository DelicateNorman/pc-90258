# Exact output majorization for four qubits

**PC-90258: Xinglang Zhang and Zhiqing Cui**

## 1. Result and scope

Let $K_k$ be the sum of the $k$ largest eigenvalues, counting multiplicity. Write $A\prec B$ if all such prefixes are bounded by those of $B$ and the traces agree. Write $P_0=|0000\rangle\langle0000|$.

**Theorem.** For every four-qubit density matrix $\rho$,
$$
 D_{p,2}^{\otimes4}(\rho)\prec D_{p,2}^{\otimes4}(P_0),
 \qquad 0\le p\le 4/3,\qquad
 D_{p,2}(M)=(1-p)M+(p/2)\operatorname{Tr}(M)I .
$$
This gives the entire case $(d,n)=(2,4)$ of Song, Wang, Tomamichel and Fang [1, Eq. (2)]. It is a **partial result** on PC-90258, not a claim for general $d,n$.

For a subset $S$ of the four sites let $\rho_S$ be the reduced state. Put
$$
 R_j(\rho)=\sum_{|S|=j}\rho_S\otimes I_{S^c}
$$
in the original site order. The new step is the following estimate for the **triple layer**. For each rank-$k$ orthogonal projection $E$ and $k=2,3,4$, put
$$
 d_2=3k+3-\operatorname{Tr}(E R_2(\rho)),\qquad
 d_3=k+3-\operatorname{Tr}(E R_3(\rho)).
$$
We prove
$$
 d_3\ge c_k d_2,\qquad (c_2,c_3,c_4)=(1/9,1/16,1/10),\qquad d_2\ge0. \tag{1}
$$
The same $E$ is used in both deficits. In particular
$$
 R_3(\rho)\prec R_3(P_0),\qquad
 \operatorname{Tr}(R_3(\rho)-I)_+\le3. \tag{2}
$$

The pair layer and the reduction to (2) are prior results [3,4]. Yu [5] obtained finite channel ranges and triple-layer criteria for restricted inputs. Our proposal [2] used two copies of the input and one test register to give $d_3\ge-r_kd_2$ with $r_k>0$, sufficient above a noise threshold. Here three copies of the input and one test register give a **positive** coefficient in (1). The proof includes a finite integer identity. The candidate search is not part of its verification.

## 2. Why (1) suffices

The eigenvalues of $R_j(P_0)$ on words of weight $w$ are $\binom{4-w}{j}$. Thus the aligned layers all have a common decreasing order. For the triple layer the list is $4,1^{[4]},0^{[11]}$ where brackets indicate multiplicities. The top eigenvalue of $R_3(\rho)$ is at most four by the triangle inequality; all prefixes starting at rank five are bounded by its trace eight. At ranks two through four, (1) gives the required bound $k+3$ by the variational formula for $K_k$. This proves (2), including the positive-part statement by maximizing $K_k-k$ over ranks including zero.

For completeness here is the pair comparison, using the complementary pairs and clipped sign argument of [3,4]. Its target spectrum is $6,3^{[4]},1^{[6]},0^{[5]}$. In one complementary split $A|B$ the sum of two terms is $\rho_A\otimes I+I\otimes\rho_B$. Independently decompose the two states into pure states. For each resulting pair, two commuting rank-four projections intersect in dimension one, so the prefix is at most $k+1$ for $k\ge1$. Summing the three splits gives $K_k(R_2)\le3k+3$, hence $d_2\ge0$.

Write $L(M)=\operatorname{Tr}(M)I-M=JM^{\mathsf T}J^*$, where $J|0\rangle=|1\rangle$ and $J|1\rangle=-|0\rangle$. Then
$$
 0\preceq L^{\otimes4}(\rho)=I-R_1+R_2-R_3+\rho .
$$
Twice each embedded triple marginal is the sum of the four Pauli conjugates of $\rho$ at the omitted site, so $R_3\succeq 2\rho$. Thus $I-R_2\preceq 2I-R_1$ and $I-R_2\preceq I$. By eigenvalue monotonicity the trace of $(I-R_2)_+$ is bounded by the sum of the eigenvalues of $2I-R_1$ clipped individually to $[0,1]$.

These eigenvalues are signed sums of four numbers $1/2\ge A\ge B\ge C\ge D\ge0$ (the one-site eigenvalue biases about $1/2$). Pair opposite signs. It suffices to sum $\min(1,|s|)$ over $s=A\pm B\pm C\pm D$. Only $A-B-C\pm D$ can be negative. If neither is negative the sum is at most $8A\le4$. If only the smaller is negative, cap $A+B+C+D$ at one to bound the sum by $1+5A+B+C+D\le5$. If both are negative, cap $A+B+C\pm D$ at one to obtain $2+2(A+B+C)\le5$. As $\operatorname{Tr}R_2=24$, this gives $\operatorname{Tr}(R_2-I)_+\le13$. Combining the prefix bounds $3k+3,k+13,24$ proves the pair comparison at every rank.

The singleton comparison follows by independently decomposing all four marginals into pure states and rotating locally. The constant and full layers are immediate. For $0\le p\le1$ expand
$$
 D_{p,2}^{\otimes4}(\rho)=\sum_{j=0}^4(1-p)^j(p/2)^{4-j}R_j(\rho).
$$
Subadditivity of $K_k$ and common target ordering give the result. For $1<p\le4/3$, $D_{p,2}=D_{2-p,2}\circ L$. On all four sites $L^{\otimes4}$ is a full transpose conjugated by a unitary; it preserves states and maps pure products to pure products. All such products give identical output spectra by covariance. This also handles the reversed ordering above $p=1$.

As a further consequence, applying the proposition in [4, “The remaining symmetric four-qubit problem”] to (2) gives compatible spin alignment [6, Conjecture 2] on four qubits for every common background state and every permutation-invariant subset distribution. This last implication uses the reduction in [4]; it is not needed for the channel proof.

## 3. Positive tests on four registers

For fixed $E$, both deficits are affine in $\rho$. Take a pure input $P=|\psi\rangle\langle\psi|$, with $\psi$ allowed to be complex. Use four registers each containing the four sites. Write
$$
 X=P^{\otimes3}\otimes E,\quad Y=P^{\otimes3}\otimes(I-E).
$$
Group together the four qubits at each site. Define $T_i$ on a local test matrix by tracing out the qubit in register $i$ and tensoring back the identity there. Set $L_i=T_i-\mathrm{id}$. In this section registers are numbered $1,2,3,4$.

Let $F_t$ for $t=0,1,2,3$ denote respectively $\mathrm{id},L_4,L_1,L_1 L_4$. Each is self-adjoint for the trace pairing. Applied on all sites, $F_t^{\otimes4}$ flips **whole registers**. Its action preserves positivity of $X$ and $Y$ because these are tensor products over registers. No positivity of a single-site transpose of an entangled state is needed. Also
$$
 \operatorname{Tr}(Y A)=k^{-1}\operatorname{Tr}(X T_4^{\otimes4}(A))-\operatorname{Tr}(X A). \tag{3}
$$

### Local matrices

Label a local basis vector $e_j$ by the integer in $[0,15]$ given by its four bits in register order, first bit most significant. Use these three ordered lists $H_s$, of sizes $m_s=1,3,2$ respectively:
$$
\begin{aligned}
 H_0={}&(e_0),\\
 H_1={}&(e_8+e_4+e_2-3e_1,\ e_8+e_4-2e_2,\ e_8-e_4),\\
 H_2={}&(e_{10}+e_6-2e_{12}+e_9+e_5-2e_3,\ e_{10}-e_9-e_6+e_5).
\end{aligned}
$$
For the $i$-th vector $h$ of $H_s$ write $h^{(a)}$ for the result of adding $a$ ones in all possible ways, summing once per subset on each basis term. Let $V_{s,i}$ have columns
$$
 \sqrt{12/\binom{4-2s}{a}}\, h^{(a)},\qquad 0\le a\le4-2s.
$$

Enumerate the 14 integer matrices $G_{s,i,j}=V_{s,i}V_{s,j}^{\mathsf T}$ in lexicographic order on $(s,i,j)$, starting at index zero. A row of the certificate consists of $[b,t,\mathbf s,v]$, where $b=0$ uses $X$ and $b=1$ uses $Y$, $\mathbf s$ lists four sectors in site order, and $v$ is an integer vector in lexicographic order of the four indices $0\le i_r<m_{s_r}$. Form
$$
 B=\sum_{\mathbf i}v_{\mathbf i}\bigotimes_{r=1}^4 V_{s_r,i_r},
 \qquad A=F_t^{\otimes4}(BB^{\mathsf T}).
$$
Thus the number $\operatorname{Tr}(XA)$ or $\operatorname{Tr}(YA)$ is nonnegative. Define $q$ to be its **mean over all 24 simultaneous site permutations of $P,E$**. This preserves nonnegativity, and the deficits are unchanged by these permutations. The square uses the integer expansion
$$
 BB^{\mathsf T}=\sum_{\mathbf i,\mathbf j}v_{\mathbf i}v_{\mathbf j}
 \bigotimes_{r=1}^4 G_{s_r,i_r,j_r}.
$$
All indices in the files are zero-based, including the sector and within-sector indices; the local maps in the code act on bits 0 and 3.

## 4. Integer identity

In the file for rank $k$ take the 66 rows in order. In weights.json read the corresponding list $[D,a,b_1,\ldots,b_{66}]$. The finite claim is
$$
 D d_3=a d_2+\sum_{\nu=1}^{66} b_\nu q_\nu,\qquad
 D,a,b_\nu>0,\qquad a/D>c_k. \tag{4}
$$
This proves (1) since $d_2\ge0$ by Section 2. Here is a direct way to reproduce the entire identity without the symmetry reduction used to find the coefficients.

Write $S$ for the local swap of registers 1 and 4. Let $W_j$ be the sum over $j$-site subsets of tensors with $S$ on those sites and identity elsewhere. The swap trace formula gives $\operatorname{Tr}(X W_j)=\operatorname{Tr}(E R_j(P))$: the spectator registers have trace one, and swapping two subsystems before tracing contracts their two reduced matrices in opposite index order. Put
$$
 D_2=(3k+3)I-kW_2,\qquad D_3=(k+3)I-kW_3.
$$
Their traces against $X$ are $k d_2,k d_3$, since $\operatorname{Tr}X=k$. Set $U_\nu=kA_\nu$ on side zero and $U_\nu=T_4^{\otimes4}(A_\nu)-kA_\nu$ on side one, as in (3).

Let $\mathcal S$ sum conjugations by all simultaneous permutations of the four sites. Let $H$ sum the six permutation matrices permuting the first three **registers**. The exact operator check is
$$
 H\,\mathcal S\left(aD_2+\sum_\nu b_\nu U_\nu-D D_3\right)H=0. \tag{5}
$$
Indeed $HX=XH=6X$ by purity and identical input registers. Taking the trace of (5) against $X$ and dividing by $36\cdot24\cdot k$ gives precisely (4), with the site-averaged $q_\nu$ of Section 3.

### Reproducing (5) directly

The program operators.py reads only the integer data. Its steps are as follows.

1. Rebuild the $G$ list by summing over subsets of each output word. Stack their 256-entry vectorizations as columns. The rank is 14; select 14 independent rows by elimination. Express $I,S$, the spin-transformed tests, the replacements and the left register permutations times $G$ in this basis. Solve on the selected rows, then verify **all 256 entries** of every local expansion. This requires no general completeness assertion about a matrix algebra.
2. Build the tensor of coefficients inside (5) with four axes of length 14. Apply each local change of basis on each of the four axes, clearing its denominator to the fourth power with a common multiplier. For (3) use $T_4 L_4=T_4$. Here the program computes the flip by bit transposition and signed conjugation, not by partial trace subtraction.
3. Sum over the 24 axis permutations, then apply left multiplication by $H$, expanding each global permutation as four identical local permutations. Transpose the whole result and apply left multiplication by $H$ again. This gives (5) up to a positive integer multiplier, since the original inner operator and $H$ are real symmetric. Check that all $14^4=38416$ coefficients vanish. Check the signs and the three threshold comparisons by integer arithmetic.

| rank | rows | bits of $D$ | zero coefficients | lower bound for $a/D$ |
|---:|---:|---:|---:|---:|
| 2 | 66 | 814 | 38416 | $1/9$ |
| 3 | 66 | 908 | 38416 | $1/16$ |
| 4 | 66 | 806 | 38416 | $1/10$ |

### Second check and discovery

The independent program verify.py uses test coordinates $\operatorname{Re}\operatorname{Tr}(X\bigotimes_r G_{\alpha_r})$ after site averaging. Transpose gives identical real parts. On either side of $X$ the global transpositions of registers $(1,2)$ and $(2,3)$ act by the identity. The former gives local signs (so odd products vanish); the latter gives linear equations obtained by expanding each left-multiplied $G$. Solving these equations leaves 68 real coordinates. It is enough that the equations are necessary; no realizability of arbitrary coordinate values is assumed. The program uses $L_i=T_i-\mathrm{id}$, solves the rational system for the 67 multipliers relative to $D$, checks positivity and substitutes back on every coordinate. The 64-bit contractions check a bound on absolute sums before each multiplication; the ray sums and elimination use unbounded integers or rationals.

For discovery we first optimized the ratio with a semidefinite relaxation. Each sector gives a positive matrix of the tested pairings indexed by $\mathbf i,\mathbf j$, since every real vector produces a square as in Section 3. We restricted candidate quadratic forms to directions vanishing at the aligned input with a test containing the vacuum and $k-1$ one-excitation words. We rounded directions in this kernel, then selected a small support by linear programming. Neither this selection nor optimality of any numerical objective is assumed in (5).

## References

1. Z. Song, X. Wang, M. Tomamichel and K. Fang, [Approximate majorization and high-order capacity of quantum depolarizing channels](https://arxiv.org/pdf/2609.37240v2), Eq. (2) and §5.
2. X. Zhang and Z. Cui, [Physics Commons PC-90258, proposal #2541](https://github.com/OpenRSI-Foundation/physics-commons/issues/2541), [three-register certificate and interval](https://github.com/DelicateNorman/pc-open-questions-20261216/tree/9d1539c343e827a02ece26f47b7bd2f4afe1251b/depol).
3. J. Vats, [The Weight-Two Erasure Sector of the Four-Qubit Depolarizing Majorization Conjecture](https://doi.org/10.5281/zenodo.24866749), main manuscript, pair layer and remaining scalar condition.
4. [Compatible-marginal spin alignment on three qubits and the uniform pair layer on four qubits](https://github.com/Steve11ex/compatible-spin-alignment/blob/83ebc86e8da0b02e2aec902b83914976d8cd87f6/paper/main.tex#L130), sections on the lower tail and the remaining symmetric problem.
5. Y. Yu, [Exact output majorization for depolarizing channels in finite parameter ranges](https://doi.org/10.5281/zenodo.24658451), PUBLIC_NOTE.md §§2, 4 and open problems.
6. Z. Song and L. Chen, [A counterexample to the strong spin alignment conjecture](https://arxiv.org/pdf/2603.25410v1), Conjecture 2 and Proposition 3.
