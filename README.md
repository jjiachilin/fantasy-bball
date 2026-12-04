# Fantasy Basketball Lineup Optimizer

This tool seeks to optimize the maximum points for a weekly matchup given a configurable window of players' 
past performances and injury likelihood subject to the constraints of availability, positional slots, 
acquisition limits. The problem is formulated as a mixed integer linear programming (MILP) problem which can 
be solved for a globally optimal solution. 

## Setup Instructions

Install python dependencies
```
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
Set account details in environment variables. Get ESPN_SWID and ESPN_S2 from your cookies after logging into
ESPN fantasy basketball page.
```
export ESPN_LEAGUE_ID="12345678"
export ESPN_TEAM_ID="1"
export ESPN_YEAR="2027"          # 2026-27 NBA season year in ESPN
export ESPN_SWID="{YOUR-SWID}"   # Required for private leagues
export ESPN_S2="YOUR_LONG_S2_COOKIE"
```
Run the script
```
python3 optimize_lineup.py
```
## Mathematical Formulation
### Sets and Parameters

*   $P$: Set of candidate players, partitioned into your initial roster $R_0$ and available free agents $F$ ($P = R_0 \cup F$).
*   $T = \{0, 1, \dots, n-1\}$: Ordered remaining days in the current matchup window.
*   $S$: Set of active starting lineup slots for each day (for example, `PG`, `SG`, `SF`, `PF`, `C`, `G`, `F`, `UTIL`).
*   $\text{pts}_{p,t} \ge 0$: Expected fantasy points scored by player $p$ on day $t$ (0 if player $p$ does not play on day $t$ or is ruled out).
*   $\text{elig}_{p,s} \in \{0, 1\}$: $1$ if player $p$'s eligible positions allow starting in slot $s$, and $0$ otherwise.
*   $r_{p,-1} \in \{0, 1\}$: Initial roster indicator, equal to $1$ if $p \in R_0$ and $0$ if $p \in F$.
*   $N_{\text{roster}}$: Maximum active roster size allowed on any single day.
*   $K_{\text{cap}}$: Maximum number of player acquisitions (adds) allowed across the remaining days in $T$.
*   $\epsilon > 0$: Small tie-breaker weight (for example, $\epsilon = 10^{-4}$) that breaks ties in favor of fewer moves.

---

### Decision Variables

For every player $p \in P$, lineup slot $s \in S$, and day $t \in T$:

*   $r_{p,t} \in \{0, 1\}$: Equals $1$ if player $p$ is on your roster at the end of day $t$, else $0$.
*   $a_{p,t} \in \{0, 1\}$: Equals $1$ if player $p$ is **added** on day $t$, else $0$.
*   $d_{p,t} \in \{0, 1\}$: Equals $1$ if player $p$ is **dropped** on day $t$, else $0$.
*   $x_{p,s,t} \in \{0, 1\}$: Equals $1$ if player $p$ is assigned to active lineup slot $s$ on day $t$, else $0$.

---

### Objective Function

Maximize total expected fantasy points across all active lineup slots and remaining days in the matchup, minus a tiny penalty per add to avoid unnecessary churn on tied schedules:

$$\max \sum_{t \in T} \sum_{p \in P} \sum_{s \in S} \text{pts}_{p,t} \, x_{p,s,t} - \epsilon \sum_{t \in T} \sum_{p \in P} a_{p,t}$$

---

### Constraints

1.  **Roster Flow Conservation:** Track how each player enters or leaves the roster from day to day:

    $$r_{p,t} = r_{p,t-1} + a_{p,t} - d_{p,t} \qquad \forall p \in P,\; \forall t \in T$$

2.  **Daily Roster Capacity:** Keep total rostered players within the league limit on every day:

    $$\sum_{p \in P} r_{p,t} \le N_{\text{roster}} \qquad \forall t \in T$$

3.  **Weekly Acquisition Cap:** Enforce the maximum number of adds remaining in the matchup window:

    $$\sum_{t \in T} \sum_{p \in P} a_{p,t} \le K_{\text{cap}}$$

4.  **One Player per Active Slot:** Assign at most one player to each lineup slot on any given day:

    $$\sum_{p \in P} x_{p,s,t} \le 1 \qquad \forall s \in S,\; \forall t \in T$$

5.  **Lineup Eligibility and Roster Membership:** A player can start in at most one slot per day, must be eligible for that slot, and must be on the roster.

    *   If same-day adds can start on the day they are added:

        $$\sum_{s \in S} x_{p,s,t} \le r_{p,t} \qquad \forall p \in P,\; \forall t \in T$$

    *   If newly added players cannot start until the following day:

        $$\sum_{s \in S} x_{p,s,t} \le r_{p,t-1} \qquad \forall p \in P,\; \forall t \in T$$

    *   Positional eligibility restriction:

        $$x_{p,s,t} \le \text{elig}_{p,s} \qquad \forall p \in P,\; \forall s \in S,\; \forall t \in T$$

6.  **Optional Drop Protection (Undroppable / Core Players):** For any player $p \in P_{\text{locked}}$ who must not be dropped:

    $$d_{p,t} = 0 \qquad \forall p \in P_{\text{locked}},\; \forall t \in T$$