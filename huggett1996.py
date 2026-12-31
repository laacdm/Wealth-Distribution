"""
Huggett (1996) -- "Wealth Distribution in Life-Cycle Economies"
Journal of Monetary Economics, 38(3), 469-494.

Version 2: calibration and model structure corrected against the primary
source (the published paper, Sections 3-4 and the Appendix), replacing
the placeholder guesses used in the first draft of this script.

CHANGES FROM v1 (see inline comments marked "PAPER:" for the source)
----------------------------------------------------------------------
  - N = 79 model periods (ages 20-98), retirement at model age R = 46
    (age 65), not J=71/J_R=46.
  - beta = 1.011 (Hurd's (1989) mortality-risk-adjusted estimate, used
    because this is the uncertain-lifetimes economy), sigma = 1.5.
  - Population grows at rate n = 0.012; the age-distribution and the
    bequest transfer both need to account for this.
  - A full tax/transfer system: a proportional income tax tau on capital
    AND labor income (funding government consumption G/Y = 0.195,
    tau = 0.195/(1-delta*K/Y)), plus a separate payroll tax theta = 0.10
    funding a FLAT social-security benefit b (not a replacement-rate
    formula) paid to everyone past retirement:  theta*w*L = b*(mass
    retired).
  - Technology level A calibrated so that w = 1 when K/Y = 3 and L = 1
    (the paper's normalization), not left at A = 1.
  - Borrowing constraint a >= a_min, with requested a_min in {0, -w}
    (both reported in the paper); the effective lower grid bound is raised
    when needed to keep consumption feasible in every earnings state. The
    terminal-age constraint remains a' >= 0.
  - Uniform asset grid (not power-spaced), spacing ~0.25-0.40 units of
    output, 41-301 points depending on specification.
  - Earnings shock: discretized with 18 equally spaced states over
    [-4*sigma_z, 4*sigma_z] (a wider Tauchen band, m=4, matching the
    paper's stated range), sigma_eps^2 = 0.045, rho = 0.96. NOTE: the
    paper adds one further extreme state at 6*sigma_z to fatten the
    right tail; that extra state is NOT implemented here (the exact
    rule for splitting probability mass into it isn't fully specified
    in the text available), so the very top tail of the earnings
    distribution will be thinner than in the original.
  - Newborns' earnings shock is drawn from N(0, sigma_y1^2) with
    sigma_y1^2 = 0.38, NOT from the unconditional stationary
    distribution of the AR(1) (those differ: cross-sectional earnings
    inequality grows with cohort age in the paper).

STILL PLACEHOLDER / NOT EXACTLY REPLICATED (flagged explicitly)
----------------------------------------------------------------------
  - survival_probabilities(): the paper uses Jordan's (1975) actuarial
    life table; a smooth synthetic mortality curve is used here instead.
  - efficiency_profile(): the paper digitizes median-earnings-by-age
    data from the Social Security Bulletin (1981), scaled by labor-force
    participation rates (Handbook of Labor Statistics, 1985) -- shown in
    their Fig. 1. A synthetic hump-shaped curve is used here instead.
  - The 19th (6*sigma_z) tail earnings state (see above).
  - The stationary distribution is constructed with the exact
    (Huggett, 1993) linear-interpolation lottery transition matrices,
    not with a histogram or simulation of agent histories.
"""

import numpy as np
from dataclasses import dataclass
from scipy.sparse import coo_matrix
from scipy.stats import norm  # type: ignore


# ----------------------------------------------------------------------
# 1. Parameters  (PAPER: Table 2 and Sections 3-4)
# ----------------------------------------------------------------------

@dataclass
class Params:
    # Demographics                                   PAPER:
    J: int = 79            # N = 79 (ages 20-98)      Table 2 / Sec 4.1
    J_R: int = 46           # R = 46 (age 65)          Table 2 / Sec 4.1
    n_pop: float = 0.012    # population growth rate   Sec 4.1

    # Preferences
    sigma: float = 1.5      # CRRA coefficient         Table 2 (baseline)
    beta: float = 1.011     # discount factor (uncertain-lifetimes case,
                             # Hurd (1989) estimate)    Table 2 / Sec 4.1

    # Technology (Cobb-Douglas: Y = A K^alpha L^(1-alpha))
    alpha: float = 0.36     # capital share             Table 2
    delta: float = 0.06     # depreciation rate         Table 2
    kY_target: float = 3.0  # used only to calibrate A: w=1 at K/Y=3,L=1
    A: float = None         # technology level; calibrated in __post_init__

    # Government / taxes
    g_y_target: float = 0.195   # government consumption / output  Sec 4.1
    theta_ss: float = 0.10      # social-security payroll tax rate Sec 4.1

    # Borrowing constraint: a_min_type in {"zero", "neg_wage"}
    a_min_type: str = "zero"     # PAPER reports both a=0 and a=-w
    a_terminal: float = 0.0      # forced a'=0 at the terminal age, ALWAYS
                                  # (even if a_min < 0 while alive)  Sec 3.2

    # Asset grid: uniform, spacing in units of output   Appendix
    a_max: float = 25.0
    grid_spacing: float = 0.30   # paper uses 0.25 (no shocks) or 0.40
                                  # (with shocks); 0.30 used as a middle
                                  # ground with 18 shock states here

    # Idiosyncratic log-earnings shock (deviation from age mean):
    #   z_t = rho * z_{t-1} + eps_t,  eps_t ~ N(0, sigma_eps_sq)
    rho_z: float = 0.96          # "regression towards the mean"  Sec 4.2
    sigma_eps_sq: float = 0.045  # PAPER: sigma_eps^2 = 0.045     Sec 4.2
    sigma_y1_sq: float = 0.38    # variance of BIRTH cohort        Sec 4.2
    n_z: int = 18                # PAPER: 18 equally spaced states Sec 4.2
    tauchen_m: float = 4.0       # PAPER: grid spans [-4 sigma_z,4 sigma_z]

    # Equilibrium solver
    tol_r: float = 1e-4
    tol_tr: float = 1e-5
    max_iter_r: int = 30
    max_iter_tr: int = 15
    r_lo: float = -0.02
    r_hi: float = 0.12
    verbose: bool = True

    def __post_init__(self):
        if self.A is None:
            # PAPER: "The technology level A is normalized so that the
            # wage equals 1.0 when the capital output ratio equals 3.0
            # and the labor input per capita is normalized at 1.0."
            L = 1.0
            K = self.kY_target ** (1.0 / (1.0 - self.alpha)) * L
            # w = (1-alpha) * A * (K/L)^alpha = 1  =>  solve for A
            self.A = 1.0 / ((1 - self.alpha) * (K / L) ** self.alpha)


# ----------------------------------------------------------------------
# 2. Demographics and income process
# ----------------------------------------------------------------------

def survival_probabilities(p: Params) -> np.ndarray:
    """
    s[j] = probability of surviving from model-age j+1 to j+2 (0-indexed).
    s[J-1] = 0 (certain death after the last period).

    PLACEHOLDER: the paper uses Jordan's (1975) actuarial life table.
    This is a smooth synthetic substitute with the right qualitative
    shape (very low mortality in the 20s-50s, rising steeply after ~70).
    """
    # Huggett (1996) uses these survival rates to model uncertain lifetimes
    # and accidental bequests; this synthetic profile is a stated substitute
    # for the paper's Jordan life-table data.
    age = np.arange(1, p.J + 1)
    real_age = 19 + age
    mortality = 0.0004 * np.exp(0.088 * (real_age - 40))
    mortality = np.clip(mortality, 0.0, 1.0)
    s = 1.0 - mortality
    s[-1] = 0.0
    return s


def efficiency_profile(p: Params) -> np.ndarray:
    """
    Deterministic age-earnings profile ybar_t (in LEVELS, i.e. exp of the
    log mean), zero (unused) after retirement.

    PLACEHOLDER: the paper digitizes median-earnings-by-age data (Social
    Security Bulletin, 1981) scaled by labor-force participation rates
    (Fig. 1 in the paper, peaking around age ~50 at roughly 1.4x the
    overall mean and starting near ~0.2x at age 20). This synthetic hump
    is calibrated to roughly match that shape.
    """
    e = np.zeros(p.J)
    age = np.arange(1, p.J_R + 1)
    real_age = 19 + age
    # hump peaking near real age 50 at about 1.4x the working-life mean
    log_e = -2.6 + 0.115 * real_age - 0.00115 * real_age**2
    e_work = np.exp(log_e)
    e_work = e_work / e_work.mean() * 1.0
    e[: p.J_R] = e_work
    return e


def earnings_shock_process(p: Params):
    """
    18-state (n_z) equally spaced discretization of the log-earnings
    deviation process z_t = rho*z_{t-1} + eps_t, over the range
    [-tauchen_m*sigma_z, +tauchen_m*sigma_z], via the standard Tauchen
    (1986) procedure.

    Returns:
      z_level   -- the LOG-deviation grid (not exponentiated)
      z_mult    -- exp(z_level), the multiplicative earnings factor
      Pi        -- (n_z, n_z) transition matrix
      pi_stat   -- stationary distribution of the chain (unconditional,
                   used only as a diagnostic -- NOT the birth distribution)

    NOTE: the paper adds one further extreme state at 6*sigma_z; that
    state is not included here (see module docstring).
    """
    # Tauchen discretization approximates the persistent age-varying earnings
    # risk in Huggett (1996); pi_stat is diagnostic, not the birth-age law.
    sigma_eps = np.sqrt(p.sigma_eps_sq)
    sigma_z = sigma_eps / np.sqrt(1 - p.rho_z**2)
    z_max = p.tauchen_m * sigma_z
    z_level = np.linspace(-z_max, z_max, p.n_z)
    step = z_level[1] - z_level[0]

    Pi = np.zeros((p.n_z, p.n_z))
    for i in range(p.n_z):
        mu = p.rho_z * z_level[i]
        for j in range(p.n_z):
            if j == 0:
                Pi[i, j] = norm.cdf((z_level[0] - mu + step / 2) / sigma_eps)
            elif j == p.n_z - 1:
                Pi[i, j] = 1 - norm.cdf((z_level[-1] - mu - step / 2) / sigma_eps)
            else:
                Pi[i, j] = norm.cdf((z_level[j] - mu + step / 2) / sigma_eps) - \
                           norm.cdf((z_level[j] - mu - step / 2) / sigma_eps)
        Pi[i] /= Pi[i].sum()

    evals, evecs = np.linalg.eig(Pi.T)
    idx = np.argmin(np.abs(evals - 1))
    pi_stat = np.real(evecs[:, idx])
    pi_stat = pi_stat / pi_stat.sum()

    z_mult = np.exp(z_level)
    return z_level, z_mult, Pi, pi_stat


def birth_distribution(p: Params, z_level: np.ndarray) -> np.ndarray:
    """
    PAPER: newborns' earnings-shock deviation is drawn from
    N(0, sigma_y1_sq), sigma_y1_sq = 0.38 -- a DIFFERENT (narrower, in
    this calibration) distribution than the unconditional stationary
    distribution implied by the AR(1) recursion. Discretized onto the
    same z_level grid using the same bin-integration method as Tauchen.
    """
    # Huggett (1996) specifies a separate earnings distribution for newborns.
    sigma_y1 = np.sqrt(p.sigma_y1_sq)
    step = z_level[1] - z_level[0]
    pi_birth = np.zeros(p.n_z)
    for j in range(p.n_z):
        if j == 0:
            pi_birth[j] = norm.cdf((z_level[0] + step / 2) / sigma_y1)
        elif j == p.n_z - 1:
            pi_birth[j] = 1 - norm.cdf((z_level[-1] - step / 2) / sigma_y1)
        else:
            pi_birth[j] = norm.cdf((z_level[j] + step / 2) / sigma_y1) - \
                          norm.cdf((z_level[j] - step / 2) / sigma_y1)
    pi_birth /= pi_birth.sum()
    return pi_birth


def make_asset_grid(p: Params, a_min: float) -> np.ndarray:
    """Uniform grid with the paper's spacing convention."""
    n_a = int(round((p.a_max - a_min) / p.grid_spacing)) + 1
    return np.linspace(a_min, p.a_max, n_a)


# ----------------------------------------------------------------------
# 3. Household problem (EGM), given prices r, w, taxes, pension, transfer
# ----------------------------------------------------------------------

def solve_household(p, r, w, tau, b, Tr, a_grid, a_min, z_mult, Pi, s, eff):
    """
    Backward induction with the Endogenous Grid Method.
    Budget (PAPER Sec 3.2, eq. (2)):
        c + a' <= a*(1 + r*(1-tau)) + (1-theta-tau)*e(z,t)*w + T + b_t
    Terminal age: a' >= 0 always (not a_min, which may be negative).
    """
    # EGM implements the paper's intertemporal choice: the survival-weighted
    # Euler equation gives consumption on endogenous asset points, then the
    # policy is interpolated back to the fixed asset grid.
    n_a, n_z = len(a_grid), p.n_z
    c_pol = np.zeros((p.J, n_a, n_z))
    a_pol = np.zeros((p.J, n_a, n_z))
    r_net = r * (1 - tau)

    def income(j, iz):
        if j < p.J_R:
            return (1 - p.theta_ss - tau) * w * eff[j] * z_mult[iz]
        else:
            return b

    # --- terminal period: consume everything, force a' = 0 ---
    for iz in range(n_z):
        resources = (1 + r_net) * a_grid + income(p.J - 1, iz) + Tr
        c_pol[p.J - 1, :, iz] = np.maximum(resources - p.a_terminal, 1e-10)
        a_pol[p.J - 1, :, iz] = p.a_terminal

    # --- backward induction ---
    for j in range(p.J - 2, -1, -1):
        c_next = c_pol[j + 1]
        for iz in range(n_z):
            Emu = (c_next ** (-p.sigma)) @ Pi[iz, :]
            rhs = p.beta * s[j] * (1 + r_net) * Emu
            c_endo = rhs ** (-1.0 / p.sigma)
            y = income(j, iz)
            a_endo = (a_grid + c_endo - y - Tr) / (1 + r_net)

            c_j = np.empty(n_a)
            a_min_endo = a_endo[0]
            constrained = a_grid <= a_min_endo
            c_j[constrained] = np.maximum(
                (1 + r_net) * a_grid[constrained] + y + Tr - a_min, 1e-10
            )
            c_j[~constrained] = np.interp(a_grid[~constrained], a_endo, c_endo)

            a_next = (1 + r_net) * a_grid + y + Tr - c_j
            a_next = np.clip(a_next, a_min, p.a_max)
            c_j = (1 + r_net) * a_grid + y + Tr - a_next

            c_pol[j, :, iz] = c_j
            a_pol[j, :, iz] = a_next

    return c_pol, a_pol


# ----------------------------------------------------------------------
# 4. Stationary cross-sectional distribution (exact method)
# ----------------------------------------------------------------------

def stationary_distribution(p, a_pol, a_grid, Pi, pi_birth, s):
    """
    Huggett (1993) exact transition-matrix method used in Huggett (1996).

    This function builds ``mu[j, ia, iz]``, which is the population mass at
    model age j, asset-grid node ia, and earnings-state node iz.  At the end,
    all age-specific masses are rescaled together so that the cross-sectional
    population sums to one.

    1. Newborn initialization
    -------------------------
    Each newborn starts at age j=0.  Their assets are set to the grid node at
    or just above zero, and their earnings states follow ``pi_birth``.  This
    is Huggett (1996)'s distinct birth earnings distribution, not the
    stationary distribution of the AR(1) earnings process.

    2. Household-state transition
    -----------------------------
    For each current age, asset node, and earnings state, the household
    chooses next-period assets ``a_next = a_pol[j, ia, iz]``.  The chosen
    asset usually falls between two grid nodes.  The exact Huggett (1993)
    lottery method splits the household mass between those surrounding nodes
    instead of rounding it to only one node:

        lower weight = (a_upper - a_next) / (a_upper - a_lower)
        upper weight = (a_next - a_lower) / (a_upper - a_lower)

    These weights sum to one, and their weighted expected asset equals
    ``a_next``.  As a result, the transition preserves probability mass and
    asset mass rather than introducing a simple histogram rounding error.

    At the same time, current earnings state iz moves to next-period state
    iz_next with probability ``Pi[iz, iz_next]``.  The sparse transition
    matrix therefore sends each current (asset, earnings) state to the two
    neighboring asset nodes for every possible earnings-state destination.

    3. Survival and population growth
    ---------------------------------
    For each age transition, the surviving fraction is ``s[j]``.  The cohort
    also enters a population growing at rate ``p.n_pop``, so its mass is
    divided by ``1 + p.n_pop``.  Thus, age j+1 receives
    ``(s[j] / (1+p.n_pop))`` times the mass arriving after the joint asset-
    earnings transition.  This creates the stationary cross-sectional age
    distribution that combines survival, mortality, and population growth.

    4. Distribution normalization
    -----------------------------
    The loop advances from age 0 through age J-2.  The final age J-1 is
    reached once but is not transitioned again.  Dividing ``mu`` by its total
    population mass makes each element a population share and makes all
    cross-sectional sums over age, assets, and earnings states equal to one.
    """
    n_a, n_z = len(a_grid), p.n_z
    mu = np.zeros((p.J, n_a, n_z))
    i0 = np.searchsorted(a_grid, 0.0)
    i0 = np.clip(i0, 0, n_a - 1)
    # Initialize newborns at the grid node at or just above zero assets, with
    # Huggett (1996)'s distinct birth earnings law, not the AR(1) stationary
    # law.  The entries across earnings states sum to one at this age.
    mu[0, i0, :] = pi_birth

    for j in range(p.J - 1):
        # Huggett (1993)'s lottery transition method (used by Huggett 1996):
        # each current (asset, earnings) state sends mass to adjacent asset
        # nodes and to next-period earnings states according to Pi.  Flattening
        # each (asset, earnings) pair into a row index allows one sparse matrix
        # to represent every possible joint state transition.
        n_states = n_a * n_z
        row_indices = []
        col_indices = []
        values = []

        for iz in range(n_z):
            # The policy choice for each current asset node in earnings state iz.
            a_next = a_pol[j, :, iz]
            # Find the lower grid-node bracket for every policy choice:
            # a_grid[idx] <= a_next < a_grid[idx+1].
            idx = np.searchsorted(a_grid, a_next) - 1
            idx = np.clip(idx, 0, n_a - 2)
            denom = a_grid[idx + 1] - a_grid[idx]
            denom = np.where(denom > 0.0, denom, 1.0)
            # Assign mass to the upper node; the complementary fraction goes
            # to the lower node.  Clipping protects against tiny numerical
            # roundoff outside the grid bracket.
            w_hi = np.clip((a_next - a_grid[idx]) / denom, 0.0, 1.0)

            origin_rows = np.arange(n_a)
            for iz_next in range(n_z):
                prob = Pi[iz, iz_next]
                if prob == 0.0:
                    continue

                # The source mass in row ia*n_z+iz is split among the lower
                # asset node and upper asset node.  Each branch is multiplied
                # by the probability of moving from iz to iz_next.
                row_indices.extend((origin_rows * n_z + iz).tolist())
                col_indices.extend((idx * n_z + iz_next).tolist())
                values.extend(((1.0 - w_hi) * prob).tolist())

                row_indices.extend((origin_rows * n_z + iz).tolist())
                col_indices.extend(((idx + 1) * n_z + iz_next).tolist())
                values.extend((w_hi * prob).tolist())

        transition = coo_matrix(
            (values, (row_indices, col_indices)),
            shape=(n_states, n_states),
            dtype=float,
        ).tocsr()
        # Survival and population growth convert the cohort transition into
        # the age-specific population mass used by Huggett (1996).
        # transition.T sends mass from source rows to destination columns.
        # Multiplying by s[j]/(1+n_pop) applies mortality and population
        # growth, after which the result is reshaped back to (asset, earnings).
        new_mu = transition.T @ mu[j].reshape(-1)
        mu[j + 1] = (
            (s[j] / (1.0 + p.n_pop)) * new_mu
        ).reshape(n_a, n_z)

    # Normalize across every age, asset node, and earnings state.  This is
    # required because the recursive demographic factors scale cohorts
    # relative to newborn mass rather than directly producing population shares.
    total_pop = mu.sum()
    mu = mu / total_pop
    return mu


# ----------------------------------------------------------------------
# 5. Aggregation
# ----------------------------------------------------------------------

def aggregate_labor(p, eff, z_mult, Pi, pi_birth, s):
    """Labor supply is exogenous, so this is computed once."""
    # Age weights incorporate survival and population growth; earnings
    # moments then determine the aggregate effective labor input.
    age_mass = np.zeros(p.J)
    age_mass[0] = 1.0
    for j in range(p.J - 1):
        age_mass[j + 1] = (s[j] / (1 + p.n_pop)) * age_mass[j]
    age_mass /= age_mass.sum()

    pi_j = pi_birth.copy()
    L = 0.0
    working_mass = 0.0
    retired_mass = 0.0
    for j in range(p.J):
        if j < p.J_R:
            Ez = pi_j @ z_mult
            L += age_mass[j] * eff[j] * Ez
            working_mass += age_mass[j]
        else:
            retired_mass += age_mass[j]
        pi_j = pi_j @ Pi
    return L, working_mass, retired_mass, age_mass


def aggregate_from_distribution(p, mu, a_pol, a_grid, s):
    # Capital is the cross-sectional asset total; dying households' chosen
    # next-period assets are the accidental bequests rebated as Tr.
    K = np.einsum("jaz,a->", mu, a_grid)
    BQ = 0.0
    for j in range(p.J):
        dying = 1.0 - s[j]
        BQ += dying * np.einsum("az,az->", mu[j], a_pol[j])
    return K, BQ


# ----------------------------------------------------------------------
# 6. General equilibrium
# ----------------------------------------------------------------------

def firm_prices(p: Params, K, L):
    KL = K / L
    r = p.A * p.alpha * KL ** (p.alpha - 1) - p.delta
    w = p.A * (1 - p.alpha) * KL ** p.alpha
    return r, w


def capital_demand(p: Params, r, L):
    KL = (p.A * p.alpha / (r + p.delta)) ** (1 / (1 - p.alpha))
    return KL * L


def income_tax_rate(p: Params, K, L):
    """PAPER: tau set so government consumption / output = 0.195,
    with tau = 0.195 / (1 - delta*K/Y) since capital income is taxed
    net of depreciation."""
    Y = p.A * K ** p.alpha * L ** (1 - p.alpha)
    return p.g_y_target / (1 - p.delta * K / Y)


def feasible_borrowing_limit(
    p, requested_limit, r_net, w, tau, b, Tr, z_mult, eff
):
    """Raise the requested debt limit when it makes consumption infeasible."""
    # The paper reports 0 and -w bounds. Discrete low-earnings states can make
    # -w violate the budget or terminal repayment constraint, so tighten only
    # as much as needed for this grid to have feasible consumption everywhere.
    working_income = (
        (1 - p.theta_ss - tau)
        * w
        * eff[: p.J_R, None]
        * z_mult[None, :]
    )
    min_income = min(float(working_income.min()), float(b)) + Tr
    min_consumption = 1e-8
    feasible_limit = requested_limit
    if r_net > 0.0:
        feasible_limit = max(
            feasible_limit,
            (min_consumption - min_income) / r_net,
        )

    gross_return = 1.0 + r_net
    if gross_return <= 0.0:
        raise ValueError(
            "The gross after-tax return must be positive to solve the "
            "household problem."
        )
    terminal_income = b + Tr
    feasible_limit = max(
        feasible_limit,
        (min_consumption - terminal_income) / gross_return,
    )
    if feasible_limit > 0.0:
        raise ValueError(
            "The income and transfer levels do not support a feasible "
            "policy from newborn assets at zero."
        )
    return feasible_limit


def solve_equilibrium(p: Params, certain_lifetimes: bool = False):
    s = survival_probabilities(p)
    if certain_lifetimes:
        s = np.ones(p.J)
        s[-1] = 0.0
    eff = efficiency_profile(p)
    z_level, z_mult, Pi, pi_stat = earnings_shock_process(p)
    pi_birth = birth_distribution(p, z_level)

    L, working_mass, retired_mass, age_mass = aggregate_labor(
        p, eff, z_mult, Pi, pi_birth, s
    )

    r_lo, r_hi = p.r_lo, p.r_hi
    Tr = 0.0
    result = {}

    # Huggett (1996) equilibrium: bisect the interest rate until household
    # asset supply from the lifecycle distribution clears firm capital demand.
    for it_r in range(p.max_iter_r):
        r = 0.5 * (r_lo + r_hi)
        K_demand = capital_demand(p, r, L)
        _, w = firm_prices(p, K_demand, L)
        tau = income_tax_rate(p, K_demand, L)

        requested_a_min = 0.0 if p.a_min_type == "zero" else -w

        b = p.theta_ss * w * L / retired_mass  # flat benefit, budget-balanced

        for it_tr in range(p.max_iter_tr):
            a_min = feasible_borrowing_limit(
                p,
                requested_a_min,
                r * (1 - tau),
                w,
                tau,
                b,
                Tr,
                z_mult,
                eff,
            )
            a_grid = make_asset_grid(p, a_min)
            c_pol, a_pol = solve_household(
                p, r, w, tau, b, Tr, a_grid, a_min, z_mult, Pi, s, eff
            )
            mu = stationary_distribution(p, a_pol, a_grid, Pi, pi_birth, s)
            K_supply, BQ = aggregate_from_distribution(p, mu, a_pol, a_grid, s)
            # Close the accidental-bequest transfer budget inside each
            # interest-rate trial before updating aggregate capital supply.
            if abs(BQ - Tr) < p.tol_tr:
                Tr = BQ
                break
            Tr = 0.5 * Tr + 0.5 * BQ

        excess = K_supply - K_demand

        if p.verbose:
            print(
                f"[r-iter {it_r:2d}] r={r:8.5f}  w={w:6.3f}  tau={tau:6.3f}  "
                f"K_s={K_supply:8.4f}  K_d={K_demand:8.4f}  exc={excess:8.4f}  Tr={Tr:6.4f}"
            )

        if abs(excess) < p.tol_r * max(1.0, K_demand):
            break
        if excess > 0:
            r_hi = r
        else:
            r_lo = r

    result.update(
        dict(
            r=r, w=w, tau=tau, b=b, theta=p.theta_ss, Tr=Tr, L=L, A=p.A,
            K_supply=K_supply, K_demand=K_demand, a_min=a_min,
            mu=mu, c_pol=c_pol, a_pol=a_pol, a_grid=a_grid,
            z_mult=z_mult, Pi=Pi, s=s, eff=eff, age_mass=age_mass,
        )
    )
    return result


# ----------------------------------------------------------------------
# 7. Statistics / summary
# ----------------------------------------------------------------------

def gini(values, weights):
    order = np.argsort(values)
    v = values[order]
    wgt = weights[order]
    cum_w = np.cumsum(wgt)
    cum_wv = np.cumsum(wgt * v)
    if cum_w[-1] <= 0 or np.isclose(cum_wv[-1], 0.0):
        return 0.0
    cum_w /= cum_w[-1]
    cum_wv /= cum_wv[-1]
    B = np.sum((cum_w[1:] - cum_w[:-1]) * (cum_wv[1:] + cum_wv[:-1])) / 2
    return 1 - 2 * B


def weighted_quantile(values, weights, quantile):
    """Return a weighted quantile for a discrete asset distribution."""
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    if cumulative[-1] <= 0:
        return np.nan
    return sorted_values[np.searchsorted(cumulative, quantile * cumulative[-1], side="left")]


def cumulative_wealth_distribution(mu, a_grid):
    """
    Return the cumulative stationary population distribution by asset.

    The CDF gives the fraction of the population with assets less than or
    equal to each asset-grid value.  It is normalized to end at one and
    provides the cumulative counterpart to the point masses in ``mu``.
    """
    wealth_mass = mu.sum(axis=(0, 2))
    cumulative_mass = np.cumsum(wealth_mass)
    total_mass = cumulative_mass[-1] if len(cumulative_mass) else 0.0
    if total_mass > 0:
        cumulative_mass = cumulative_mass / total_mass
    else:
        cumulative_mass = np.zeros_like(cumulative_mass)
    return a_grid, cumulative_mass


def lifecycle_statistics(mu, a_grid):
    """Calculate mean, quantiles, and wealth Gini by age."""
    age_mass = mu.sum(axis=(1, 2))
    age_assets = np.einsum("jaz,a->j", mu, a_grid) / age_mass
    age_quantiles = np.array([
        [weighted_quantile(a_grid, mu[j].sum(axis=1), q) for q in (0.10, 0.25, 0.50)]
        for j in range(mu.shape[0])
    ])
    age_gini = np.array([
        gini(
            np.broadcast_to(a_grid[:, None], mu[j].shape).reshape(-1),
            mu[j].reshape(-1),
        )
        for j in range(mu.shape[0])
    ])
    return age_assets, age_quantiles, age_gini


def summarize(p: Params, res: dict):
    mu, a_grid = res["mu"], res["a_grid"]
    assets_full = np.broadcast_to(a_grid[None, :, None], mu.shape).reshape(-1)
    weights_full = mu.reshape(-1)

    mean_a = np.sum(weights_full * assets_full)
    g = gini(assets_full, weights_full)
    Y = res["A"] * res["K_supply"] ** p.alpha * res["L"] ** (1 - p.alpha)

    print("\n===== Equilibrium summary =====")
    print(f"Interest rate r          : {res['r']*100:7.3f} %")
    print(f"Wage rate w               : {res['w']:9.4f}")
    print(f"Income tax rate tau       : {res['tau']*100:7.3f} %")
    print(f"Payroll (SS) tax theta    : {res['theta']*100:7.3f} %")
    print(f"Aggregate labor L         : {res['L']:9.4f}")
    print(f"Capital-output ratio K/Y  : {res['K_supply']/Y:7.3f}")
    print(f"Social security benefit b : {res['b']:9.4f}")
    print(f"Bequest transfer Tr       : {res['Tr']:9.4f}")
    print(f"Borrowing limit a_min     : {res['a_min']:9.4f}")
    print(f"Mean assets               : {mean_a:9.4f}")
    print(f"Wealth Gini coefficient   : {g:9.4f}")

    age_assets, age_quantiles, age_gini = lifecycle_statistics(mu, a_grid)
    cumulative_assets, cumulative_population = cumulative_wealth_distribution(mu, a_grid)
    return dict(
        mean_a=mean_a,
        gini=g,
        age_assets=age_assets,
        age_quantiles=age_quantiles,
        age_gini=age_gini,
        cumulative_assets=cumulative_assets,
        cumulative_population=cumulative_population,
    )


# ----------------------------------------------------------------------
# 8. Run
# ----------------------------------------------------------------------

if __name__ == "__main__":
    params = Params()
    res = solve_equilibrium(params)
    stats = summarize(params, res)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        real_age = 19 + np.arange(1, params.J + 1)
        plt.figure(figsize=(7, 4.5))
        plt.plot(real_age, stats["age_assets"])
        plt.xlabel("Age")
        plt.ylabel("Mean assets")
        plt.title("Life-cycle mean asset profile (Huggett 1996 - style model, v2)")
        plt.tight_layout()
        plt.savefig("/Users/luisaalanizcastillo/jupyter_workflow/Hugget 1996/lifecycle_assets_v2.png", dpi=150)
        print("\nSaved figure: /Users/luisaalanizcastillo/jupyter_workflow/Hugget 1996/lifecycle_assets_v2.png")
    except Exception as e:
        print("Plotting skipped:", e)
