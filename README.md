# Fantasy Basketball Lineup Optimizer

This tool seeks to optimize the maximum points for a weekly matchup given a configurable window of players' 
past performances and injury likelihood subject to the constraints of availability, positional slots, 
acquisition limits. The problem is formulated as a mixed integer linear programming (MILP) problem which can 
be solved for a globally optimal solution. 

## Setup Instructions

Install dependencies with uv
```
uv sync
source .venv/bin/activate   # or run everything as `uv run python ...`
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

All commands run from the repo root as modules (`python -m package.script`), so imports between
the folders resolve.

Train the transformer projection model once (and again after adding a new season of data;
~16 min per seed on CPU):
```
python -m training.train_live --method transformer
# saves data/checkpoints/nn_live_espn_standard.pt
python -m training.train_live --method "transformer seeds=0,1,2"   # average 3 seeds (~3x longer)
python -m training.train_live --method transformer --scoring yahoo_default
```

Optionally, train LightGBM for `--predictor lgbm`:
```
python -m training.train_live --method lgbm   # saves data/checkpoints/gbm_live_espn_standard.txt
```

Run the optimizer
```
python -m optimizer.optimize_lineup                        # transformer projections (default)
python -m optimizer.optimize_lineup --predictor lgbm       # LightGBM projections
python -m optimizer.optimize_lineup --predictor handbuilt  # hand-built DEFAULT_METHOD instead
python -m optimizer.optimize_lineup -a 3 -p "Nikola Jokić" --skip-today
```

| Option | Default | Meaning |
|---|---|---|
| `-a`, `--acquisitions` | `ACQUISITIONS_LEFT` env or 4 | Adds left this week |
| `-p`, `--protect` | none | Players who must not be dropped |
| `--skip-today` | off | Start from tomorrow (after today's first tip-off) |
| `--fa-pool-size` | 50 | Top free agents considered by the solver |
| `--predictor` | `transformer` | `transformer`, `lgbm` or `handbuilt` |

Projections use the transformer with player, rotation and matchup encoders
([predictor/transformer.py](predictor/transformer.py), `LiveTransformer`), the best method in the
backtest. It reads this season's box scores
from NBA.com (via `nba_api`, cached once a day) and builds the same inputs it was trained on
(each player's last 32 games, his team's rotation, the opponent's recent games, and LightGBM's
row features), predicting each upcoming game separately (opponent, back-to-back, days ahead).
Players it can't match to NBA.com by name, or with fewer than 5 games, and every player if the
model file or NBA.com is unavailable, fall back to `DEFAULT_METHOD`. Vegas lines are
not used live. For custom scoring, each player's predictions are scaled by the ratio of his ESPN
league points to ESPN-standard points this season.

## Project Layout

| Folder | Contents |
|---|---|
| [optimizer/](optimizer/) | `optimize_lineup.py` (the CLI), `optimizer.py` (the MILP), `models.py` (data classes) |
| [predictor/](predictor/) | Every prediction method behind one interface ([base.py](predictor/base.py): `Predictor.fit` / `predict` / `save_live`), looked up by name with `get_predictor(name)` in [\_\_init\_\_.py](predictor/__init__.py): hand-built formulas ([formulas.py](predictor/formulas.py)), LightGBM ([lgbm.py](predictor/lgbm.py)), the transformer ([transformer.py](predictor/transformer.py)), shared row features ([features.py](predictor/features.py)) and live inputs ([live.py](predictor/live.py)) |
| [sources/](sources/) | Data: ESPN league API ([espn.py](sources/espn.py)), NBA box scores, Vegas lines and positions ([nba.py](sources/nba.py)), game logs and teammate absences ([game_logs.py](sources/game_logs.py)), fantasy point rules ([fantasy_points.py](sources/fantasy_points.py)) |
| [evaluation/](evaluation/) | [backtest.py](evaluation/backtest.py), the one evaluation script for every method |
| [training/](training/) | [train_live.py](training/train_live.py) (live models), [plot_training.py](training/plot_training.py) (training curves) |

To add a method, subclass `Predictor` in `predictor/` and register its name in `get_predictor`; the
backtest then evaluates it on the same rows as everything else.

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

## Prediction Methods

Every method predicts a player's **fantasy points per game** for upcoming games. It uses only the games
he has already played, plus last season for methods that use a prior. All methods are in
[predictor/](predictor/) and are looked up by name with `get_predictor(name)` (hand-built formulas:
[predictor/formulas.py](predictor/formulas.py), `get_method(name)`). Fantasy point rules
(ESPN standard, Yahoo default, ...) are in [sources/fantasy_points.py](sources/fantasy_points.py),
separate from the methods. Names can be combined: `mean(transformer; lgbm)` averages two methods. The live tool uses the transformer (below) and falls back to `DEFAULT_METHOD` (currently
`min n=8 fm=0.20 fr=season`) for players the model can't cover.

### Base methods

| Name | How it predicts |
|---|---|
| `season avg` | Average of every game played so far this season. |
| `last 5 avg` | Raw average of the last 5 games. |
| `old 50/30/20 blend` | 50% last-7-days average + 30% last-15-days average + 20% season average (the tool's original method). |
| `shrink n=N f=F` | **Consistency-weighted shrinkage.** Starts at the season average and moves toward the last *N* games by a credibility weight $w = N / (N + k)$, where $k = \left(\frac{\text{per-game SD}}{F \cdot \text{season avg}}\right)^2$. Erratic players (high SD) barely move after one big game; steady players follow a real trend quickly. *F* is how much a player's true level plausibly shifts within a season. |
| `min n=N fm=FM fr=FR` | **Minutes × points per minute.** Fantasy points = minutes × per-minute rate, and the two are modeled separately. Projected minutes are shrunk toward recent games with shift *FM*, because minutes change for lasting reasons like injuries, rotation changes and trades. The per-minute rate, a stabler skill, is the season rate (`fr=season`) or shrunk with shift *FR*. |
| `min n=8 fm=0.20 prior=P k=K` | Minutes model where the per-minute rate starts from a **prior** worth *K* minutes of play: $\text{rate} = \frac{\text{points} + K \cdot \text{prior rate}}{\text{minutes} + K}$. The prior is the player's own rate last season (`last season`, falling back to the league rate if he played < 200 minutes) or always the league-wide rate (`league`). This fixes noisy rates early in the season. |
| `ewma pts h=H` | Recency-weighted points average where each game's weight halves every *H* games. |
| `ewma min h=H` | Recency-weighted minutes (half-life *H*) × season points per minute. |
| `ewma min h=H prior=last season k=K` | Recency-weighted minutes (half-life *H*) × the prior-blended per-minute rate above. **Best hand-built method in the backtest** at `h=5 k=250`. |

### Per-game adjustments

These multiply any base method's prediction for a specific upcoming game. In the backtest they are
named by appending to the base method, e.g. `ewma min h=5 prior=last season k=250 +opp+tm b=0.25 pos=0`.

| Suffix | Adjustment |
|---|---|
| `+opp` | **Opponent factor.** For each opponent: points scored against them ÷ the scorers' own averages, over all games so far. 2000 expected points at a factor of 1.0 are added, so early-season factors stay near 1. |
| `+b2b` | **Back-to-back factor**, estimated the same way from games where the team played the day before. |
| `+tm b=B pos=S` | **Teammates out.** A rotation player (projected ≥ 12 min) who missed his team's last 2 games counts as out, and his minutes go to healthy teammates: $\text{extra} = B \times \text{his minutes} \times (1 - \text{absorbed}) \times \text{share}$. *Share* is the player's projected minutes as a fraction of the healthy teammates' total, and teammates who share a position with the absent player count (1 + *S*)× as much. *Absorbed* is how much of the absence the player's recent minutes already reflect, so long absences aren't counted twice. The prediction is scaled by (minutes + extra) / minutes, and minutes are capped at 38. |
| `+vegas a=A bo=BO` | **Vegas lines.** Implied team total = total/2 − spread/2. The factor is $(\text{implied total} / \text{player's usual implied total})^A$. For expected blowouts (spread beyond 6), starters are scaled down and bench players up by *BO* per point of extra spread. Each factor is clipped to [0.65, 1.35]. Lines come from ESPN's public odds API (median across sportsbooks). |

### LightGBM model ([predictor/lgbm.py](predictor/lgbm.py))

A gradient-boosted tree model that predicts points per game for each upcoming game. Features:

- **Recent form:** season, last-3/5/10 and recency-weighted points and minutes, per-game SD.
- **Last season:** rate, minutes and games.
- **Availability:** days since last game, team games missed recently, teammate minutes vacated or redistributed.
- **The game itself:** days ahead, back-to-back, home/away, opponent factor, Vegas implied total and spread (only for games ≤ 1 day ahead).
- **Baseline:** the best hand-built method's prediction.

It is trained walk-forward: each test season is predicted by a model trained only on earlier seasons
(back to 2015-16). The last training season is used for early stopping, then the model is refit on
all training seasons. Season-level features (league scoring rate, week of season) are dropped by
default because they made the model drift and over-predict whole seasons.

```
python -m evaluation.backtest --methods lgbm "lgbm residual"   # direct vs correct-the-baseline
python -m training.train_live --method lgbm                    # train on every season, save live
```

### Transformer model

A neural alternative to LightGBM; see [Transformer Model](#transformer-model) below.

## Transformer Model

[predictor/transformer.py](predictor/transformer.py) predicts fantasy points for each of a player's
remaining games this week, like LightGBM, but reads raw sequences instead of hand-made summaries:
the player's own recent box scores, optionally his current teammates and the opponent's recent
games. Each sequence is read by an **encoder** (a small transformer) that turns it into a vector of
64 numbers; a **head** (a small fully connected network) combines those vectors with facts about
the target game into one prediction.

### Architecture

```mermaid
flowchart TB
    subgraph PE["Player encoder: once per player and run day"]
        direction TB
        T["His last 32 games before the run day<br/>23 numbers per game"]
        T --> E["Linear 23 → 64<br/>+ learned position embedding"]
        E --> L["3 transformer layers<br/>4-head causal self-attention, feed-forward 64 → 128 → 64"]
        L --> S["Player state: 64 numbers<br/>output at his most recent game"]
    end

    subgraph RE["Rotation encoder, --rotation: once per player and run day"]
        direction TB
        TM["Up to 16 current teammates<br/>10 numbers each"]
        TM --> RE1["MLP 10 → 64 → 64, plus an empty slot<br/>1 transformer layer: teammates attend to each other"]
        RE1 --> RA["Cross-attention, query from the player state<br/>→ 64 numbers"]
    end

    subgraph ME["Matchup encoder, --matchup: once per target game"]
        direction TB
        OP["Opponent's last 10 games<br/>10 numbers each"]
        OP --> ME1["MLP 10 → 64 → 64 + recency embedding, plus an empty slot<br/>1 transformer layer"]
        ME1 --> MA["Cross-attention, query from player state + game facts<br/>→ 64 numbers"]
    end

    Q["Target game facts: 4 numbers<br/>days since his last game, home, back-to-back, new season"]
    X["Row features: 22 numbers<br/>days ahead, opponent factor, Vegas lines, teammates out,<br/>season and last-season averages, position, formula prediction"]
    NG["Next-game head, from pretraining<br/>MLP 68 → 128 → 64 → 1"]

    S --> RA
    S --> MA
    Q --> MA
    S --> NG
    Q --> NG
    S --> H
    RA --> H
    MA --> H
    Q --> H
    NG --> H
    X --> H
    H["Fine-tuning head<br/>MLP → 128 → 64 → 1, last layer starts at zero"]
    H --> O["Prediction = offset + 10 × output<br/>offset: formula prediction, residual target, or average game, direct target"]
```

**Inputs.**

| Input | Size | Contents |
|---|---|---|
| Game token | 23 per game | Fantasy points and 16 box-score stats (minutes, points, rebounds, offensive rebounds, assists, steals, blocks, turnovers, field goals, 3s and free throws made and attempted, fouls, plus-minus), z-scored with training-season statistics; flags for home, win, back-to-back, first game of a season, team change; log of days since his previous game |
| Teammate | 10 each, up to 16 | Last-5 and last-10 minutes and points, last-10 rebounds and assists, played the team's last game, share of the last 5 played, current missed-games streak, log days since his last game. Teammates are everyone who played in the team's last 10 games this season and is still on the team, most minutes first |
| Opponent game | 10 each, last 10 | Fantasy points, points, rebounds, assists and 3s allowed, pace, own fantasy output, win, home, log days before the run day |
| Target game facts | 4 | Log days since his last game, home, back-to-back, first game of a new season |
| Row features | 18 + 4 missing flags | The LightGBM daily-row features: days ahead, opponent factor, Vegas implied total and spread (≤ 1 day ahead), teammate minutes vacated and redistributed, team games missed, games played, season points and minutes per game, last-season rate, minutes and games, position (G/F/C), days since his last game, and the formula's prediction. z-scored; missing values (e.g. Vegas lines) are set to 0 with a flag |

Histories cross into earlier seasons. Everything uses only games before the run day.

**What each piece does.**

- **Player encoder.** A causal transformer: each game can only attend to itself and earlier games,
  so pretraining can predict every next game in one pass without seeing the answer. The state at
  his most recent game summarizes his form. The encoder runs once per player and run day and is
  shared by all of his remaining games that week.
- **Rotation encoder.** Teammates first attend to each other (one transformer layer), so each
  teammate's vector reflects the rest of the rotation. The player's state then queries the
  teammates through cross-attention: in effect, "which teammates matter for my minutes and
  usage?" An always-present empty slot lets the attention pick "nobody", which also handles
  rosters with no history.
- **Matchup encoder.** The same pattern over the opponent's recent games, with a recency
  embedding so the model knows which game was most recent. The query includes the target game's
  facts, so it gives one output per target game.
- **Next-game head.** The pretraining head's prediction for the target game is passed to the
  fine-tuning head as one more input.
- **Fine-tuning head.** An MLP (dropout 0.1) over the concatenated vectors and features. Its last
  layer starts at exactly zero, so before fine-tuning the model predicts its offset: the formula
  (`--target residual`, the default) or the training average per game (`--target direct`).
  Outputs are in units of 10 fantasy points.

Transformer layers use pre-normalization (layer norm before attention and before the
feed-forward network), feed-forward width 2 × 64 with ReLU, and no dropout. A layer norm
follows each encoder.

#### Mathematical formulation

Notation: $d = 64$ (width), $H = 4$ heads of size $d_h = d/H = 16$, $L = 32$ (history length).
$[a; b]$ is concatenation. Every $W$, $b$, $\gamma$, $\beta$ is learned; layers do not share
weights.

**Building blocks.** Layer norm over the $d$ features of one vector:

$$
\mathrm{LN}(z) = \gamma \odot \frac{z - \bar z}{\sqrt{\sigma_z^2 + \epsilon}} + \beta
$$

Multi-head attention of queries $Q \in \mathbb{R}^{n_q \times d}$ over keys and values
$Z \in \mathbb{R}^{n \times d}$, with mask $M \in \{0, -\infty\}^{n_q \times n}$:

$$
\mathrm{head}_k = \mathrm{softmax}\!\left(\frac{(Q W^Q_k)(Z W^K_k)^\top}{\sqrt{d_h}} + M\right) Z W^V_k,
\qquad
\mathrm{MHA}(Q, Z; M) = [\mathrm{head}_1; \dots; \mathrm{head}_H]\, W^O
$$

with $W^Q_k, W^K_k, W^V_k \in \mathbb{R}^{d \times d_h}$ (biases omitted). A pre-norm
transformer layer on a sequence $Z$:

$$
U = Z + \mathrm{MHA}(\mathrm{LN}(Z), \mathrm{LN}(Z); M),
\qquad
\mathrm{Layer}(Z; M) = U + \mathrm{ReLU}(\mathrm{LN}(U) W_1 + b_1) W_2 + b_2
$$

with $W_1 \in \mathbb{R}^{d \times 2d}$, $W_2 \in \mathbb{R}^{2d \times d}$. The heads use a
3-layer perceptron, where dropout (rate 0.1) is active only in training:

$$
f(z) = w_3^\top\, \mathrm{GELU}\big(W_2\, \mathrm{Dropout}(\mathrm{GELU}(W_1 z + b_1)) + b_2\big) + b_3,
\qquad 128 \text{ then } 64 \text{ hidden units}
$$

**Player encoder.** For player $i$ on run day $r$, let $x_1, \dots, x_n \in \mathbb{R}^{23}$
($n \le L$) be the tokens of his last $n$ games before $r$, oldest first. The 17 box-score
values are z-scored with the mean and SD over all player-games in the training seasons:
$x_{t,c} = (\text{raw}_{t,c} - \mu_c) / \sigma_c$. Then

$$
h^{(0)}_t = W_e x_t + b_e + p_t, \qquad
h^{(\ell)} = \mathrm{Layer}_\ell\big(h^{(\ell-1)}; M^{\text{causal}}\big)\ \ (\ell = 1, 2, 3), \qquad
\tilde h_t = \mathrm{LN}\big(h^{(3)}_t\big)
$$

where $p_t$ is a learned position embedding and $M^{\text{causal}}_{tu} = 0$ if $u \le t$, else
$-\infty$, so game $t$ only sees games $1, \dots, t$. The **player state** is the output at
the most recent game, $s = \tilde h_n \in \mathbb{R}^d$.

**Target game.** For each of his remaining games $j$ this week (through Sunday):

- $g_j \in \mathbb{R}^4$: log days since his last game, home, back-to-back, first game of a new season;
- $c_j \in \mathbb{R}^{22}$: the 18 z-scored row features (missing values set to 0) and 4 missing-value flags.

**Rotation encoder** (optional). Teammate feature vectors $a_1, \dots, a_m \in \mathbb{R}^{10}$
($m \le 16$) are embedded, prefixed with a learned empty slot $e_\varnothing$, passed through one
layer without a causal mask, then queried by the player state:

$$
E = \big[e_\varnothing;\ \phi(a_1); \dots; \phi(a_m)\big], \qquad
\phi(a) = W_b\, \mathrm{GELU}(W_a a + b_a) + b_b
$$

$$
\rho = \mathrm{LN}\Big(\mathrm{MHA}\big(W_q s + b_q,\ \mathrm{Layer}(E; M^{\text{pad}}); M^{\text{pad}}\big)\Big) \in \mathbb{R}^d
$$

$M^{\text{pad}}$ masks empty teammate slots ($-\infty$). Because the empty slot is always
present, the softmax is always defined.

**Matchup encoder** (optional). The opponent's last $K \le 10$ games $o_1, \dots, o_K$ (most
recent first) are embedded the same way plus a learned recency embedding $q_k$. The query also
sees the target game, so the output is per game $j$:

$$
O = \big[e'_\varnothing;\ \phi'(o_1) + q_1; \dots; \phi'(o_K) + q_K\big], \qquad
\omega_j = \mathrm{LN}\Big(\mathrm{MHA}\big(W'_q [s; g_j] + b'_q,\ \mathrm{Layer}'(O; M^{\text{pad}}); M^{\text{pad}}\big)\Big)
$$

**Prediction.** The pretrained next-game head gives $\nu_j = f_{\text{ng}}([s; g_j])$, and the
fine-tuning head combines everything:

$$
\hat y_j = \beta_j + 10 \cdot f_{\text{head}}\big([s;\ \rho;\ \omega_j;\ g_j;\ \nu_j;\ c_j]\big)
$$

$\rho$ and $\omega_j$ are left out when the encoders are off, so the head input has
$64 + 4 + 1 + 22 = 91$ dimensions plain and $219$ with both encoders. The offset is
$\beta_j = $ the formula's prediction for game $j$ (`--target residual`) or
$\beta_j = \mu_{\text{fpts}}$, the training mean of fantasy points per game (`--target direct`).
The last layer of $f_{\text{head}}$ starts at zero ($w_3 = 0$, $b_3 = 0$), so the untrained
model predicts $\hat y_j = \beta_j$.

The rest-of-week prediction is $\sum_j \hat y_j$. With seeds $1, \dots, S$ the models are
averaged, $\hat y_j = \frac{1}{S} \sum_{k=1}^{S} \hat y^{(k)}_j$. Live predictions are then
clipped at 0 and scaled to the league's scoring.

**Pretraining objective.** For a window $x_1, \dots, x_{n+1}$ ($n \le L$) of one player's career,
each position predicts the next game's z-scored fantasy points
$z_{t+1} = (y_{t+1} - \mu_{\text{fpts}}) / \sigma_{\text{fpts}}$ from that game's facts $g_{t+1}$:

$$
\mathcal{L}_{\text{pre}} = \frac{1}{\sum_w n_w} \sum_{w \in \text{batch}} \sum_{t=1}^{n_w} \Big(f_{\text{ng}}\big([\tilde h_{w,t};\ g_{w,t+1}]\big) - z_{w,t+1}\Big)^2
$$

the mean over every valid position of the windows $w$ in a batch. Causal masking lets one pass train all $n$
positions without any position seeing its own target.

**Fine-tuning objective.** Mean squared error over the target games $j$ of the player-runs in a
batch, in units of 10 points:

$$
\mathcal{L}_{\text{ft}} = \frac{1}{|J|} \sum_{j \in J} \left(\frac{\hat y_j - y_j}{10}\right)^2
$$

minimized with AdamW for all parameters, including the player encoder unless it is slowed or
frozen with `--encoder-lr-mult`.

**Size.**

| Part | Parameters |
|---|---|
| Player encoder (embedding, position embedding, 3 layers, final norm) | 104,128 |
| Next-game head | 17,153 |
| Rotation encoder | 59,328 |
| Matchup encoder | 60,224 |
| Fine-tuning head | 20,097 plain, 36,481 with both encoders |
| **Total** | **141,378 plain, 277,314 with both encoders** |

The width, layers, heads and history length have not been tuned; see the TODO list.

### Training

Each model uses only seasons before the one it predicts.

1. **Pretraining.** Every career game log from 1996-97 up to the last allowed season, cut into
   33-game windows that overlap by half. The player encoder plus the next-game head predict each
   window position's next game (fantasy points, z-scored) from the games so far and that game's
   facts. Box scores only. 4 epochs, AdamW at learning rate 1e-3 with a one-cycle schedule.
   Cached per last season and seed in `data/checkpoints/`, so all variants share it.
2. **Fine-tuning.** The daily-protocol rows from predictor/features.py, 2015-16 up to the last allowed
   season: about 49,000 player-runs per season, one per player and run day, with one row per
   remaining game that week. Mean squared error on per-game fantasy points, batches of 512
   player-runs, AdamW at 3e-4 (weight decay 0.01, gradient clipping 1.0, one-cycle schedule), for
   a fixed number of epochs. No validation split and no refit. `encoder-lr=` slows (or, at
   0, freezes) the player encoder; `no-pretrain` skips step 1.

The design is chosen by the method name: `transformer` alone is the live design, and options
after it change one setting (space-separated, inside the quotes):

| Option | Default | Meaning |
|---|---|---|
| `direct`, `residual` | `direct` | Predict points, or a correction to the best formula |
| `-rotation`, `-matchup`, `plain` | both encoders on | Drop one encoder, or both |
| `tm-positions` | off | Rotation encoder also sees teammates' positions |
| `minutes=aux`, `minutes=factor` | off | Also predict minutes (extra loss), or points = minutes × rate |
| `pretrain-minutes`, `no-pretrain` | off | Minutes in pretraining; skip pretraining |
| `epochs=N` | 4 | Fine-tuning epochs |
| `lr=X`, `encoder-lr=X` | 3e-4, 1.0 | Learning rate; player encoder multiplier |
| `d=N` | 64 | Width |
| `seeds=0,1,2` | 0 | One model per seed; predictions are averaged |
| `monitor` | off | Log validation metrics after every epoch (dev runs) |
| `max-groups=N` | all | Smoke test on a few batches; saves nothing |

**Three stages**, so the test seasons are only used once. All of them go through the same
scripts as every other method:

- **Dev:** `--seasons 2022-23` trains through 2021-22 and validates on 2022-23 (add `monitor`
  for per-epoch metrics). The design and the number of epochs are chosen here.
- **Test:** the default seasons, 2023-24 to 2025-26. For each one the chosen design is trained on
  every earlier season and compared with every other method on identical rows.
- **Live:** [training/train_live.py](training/train_live.py) trains on every complete season
  (through 2025-26) and saves `data/checkpoints/nn_live_{scoring}.pt` for
  `optimizer.optimize_lineup --predictor transformer` (`LiveTransformer`). Seeds are averaged. Live
  inputs are built the same way as LightGBM's ([predictor/live.py](predictor/live.py)) plus the
  player's last 32 games from this and the previous 4 seasons, normalized with the statistics
  saved at training time.

```
# dev: compare designs on 2022-23 (~11 min per variant and seed on CPU)
python -m evaluation.backtest --seasons 2022-23 --methods transformer "transformer tm-positions"
python -m evaluation.backtest --seasons 2022-23 --methods "transformer monitor" > data/nn_dev_X.txt
python -m training.plot_training                 # chart of every data/nn_dev_*.txt log
# test: the chosen design against LightGBM and the formulas
python -m evaluation.backtest --methods transformer lgbm "mean(transformer; lgbm)"
# live
python -m training.train_live --method transformer
# train / predict on the GPU (CUDA or ROCm) instead of CPU --default is --device cpu;
# use --device auto to use the GPU when one is present, or --device cuda to require it.
python -m training.train_live --method transformer --device cuda
python -m evaluation.backtest --methods transformer --device auto
python -m optimizer.optimize_lineup --predictor transformer --device cuda
```

### Checkpoints

All model weights live in `data/checkpoints/`. Names record the settings, so a run with different
settings never loads the wrong file:

| File | One per |
|---|---|
| `nn_pretrain_{scoring}_1996-97_{last season}_d{width}_L{history}_e{pretrain epochs}_s{seed}.pt` | Pretrained player encoder and next-game head, reused by every variant |
| `nn_final_{scoring}_{design}_ep{epochs}_pre{pretrain epochs, 0 = none}_d{width}_..{last season}_s{seed}.pt` | Model trained through a season; rerunning the backtest loads it instead of retraining (`monitor` runs don't save one) |
| `nn_live_{scoring}.pt` | Live model, all seeds; design and settings are stored inside |
| `gbm_live_{scoring}.txt`, `.json` | Live LightGBM model and metadata |

`python -m evaluation.backtest --save PATH` saves every method's per-game predictions for later
comparisons. Smoke tests (`max-groups=`) save nothing.

### Dev results (validation on 2022-23, ESPN standard scoring)

Rest-of-week MAE minus the best formula (`ewma min h=5 prior=last season k=250 +opp`, 14.134 on
2022-23), in fantasy points per player-week; negative = better. Validation-season numbers, so not
comparable with the test-season table in "Results". Chart: `data/training_progress.png`.

**Round 1 and encoder ablation** (5-epoch schedule, 2 seeds, best epoch):

| Variant | Best epoch | vs formula | Seed range |
|---|---|---|---|
| Correct the formula, pretrained, full fine-tuning (reference) | 3 | −0.195 | −0.214..−0.176 |
| Predict points directly (`--target direct`) | 3 | −0.238 | −0.280..−0.195 |
| No pretraining | 2 | −0.164 | −0.211..−0.117 |
| Frozen player encoder | 4 | −0.184 | −0.201..−0.167 |
| Player encoder learning rate ×0.1 | 4 | −0.189 | −0.199..−0.179 |
| + rotation encoder | 3 | −0.209 | −0.237..−0.181 |
| + matchup encoder | 3 | −0.210 | −0.237..−0.182 |
| + rotation + matchup encoders | 3 | −0.199 | −0.207..−0.191 |
| Direct + rotation + matchup encoders | 4 | −0.243 | −0.253..−0.232 |

Every variant beats the formula. Pretraining helps (about 0.03). Freezing or slowing the encoder
roughly matches full fine-tuning. With the formula-correction target the encoders' gains are
within seed noise; with the direct target they help, as the 5-seed comparison below confirms.
Per-game RMSE barely separates the variants (12.53 to 12.58, vs 12.681 for the formula).

**5 seeds, paired on identical rows** (each design trained with its own epoch count; seed
average = what the live model uses):

| | Direct, 3 epochs | Direct + rotation + matchup, 4 epochs |
|---|---|---|
| Seeds 0-4 | −0.233, −0.201, −0.183, −0.235, −0.193 | −0.213, −0.231, −0.224, −0.256, −0.247 |
| Mean of single seeds (sd) | −0.209 (0.023) | **−0.234** (0.017) |
| Seed average | −0.227 | **−0.247** |
| Per-game RMSE (single-seed mean) | 12.566 | **12.536** |

Encoders vs plain direct, seed averages: **−0.020** points per player-week, 95% CI
[−0.033, −0.007] from a bootstrap over the 24 validation weeks (encoders better in 100% of
resamples), and better on 4 of 5 seeds. Averaging seeds adds about 0.015-0.02 to either design.
The 2-seed direct result (−0.238) was flattered by one seed; its single-model level is about
−0.21. This is one validation season; the test seasons 2023-24 to 2025-26 are the real test.

**Teammate positions** (`transformer tm-positions`, the rotation encoder also sees each
teammate's G/F/C position, 1 seed): 13.939 week MAE at epoch 4 vs 13.921 for the live design.
No gain, so it stays off.

**Team minutes budget** (`transformer minutes=budget`, 1 seed). A player's minutes are a softmax
share of a learned team budget (starting at 240) among him and his run-day teammates. Each
teammate's claim starts at his recent minutes × his share of the team's last 5 games and is
corrected by the rotation encoder, so an out-streak teammate's minutes go to the others. Points
= those minutes × a learned rate multiplier on the formula, as in `minutes=factor`. The roster
is the one known on the run day, not the players who actually played the target game, which
would leak who sat out. 13.956 week MAE at epoch 4 (13.944 at epoch 3) vs 13.921; minutes MAE
5.14 vs 5.24 for the formula's minutes. No gain, also with a teammate out (14.01 vs 13.97), so it
stays off. Like `minutes=factor`, tying points to a minutes × rate split seems to cost more than
the structure adds. Log: `data/nn_dev_budget_s0.txt`.

## Backtesting Methodology

[evaluation/backtest.py](evaluation/backtest.py) evaluates every method in
[predictor/](predictor/) (formulas, LightGBM, the transformer, averages) with one script, on
identical rows. It is **league-agnostic**: game logs come from public NBA box scores
(stats.nba.com via `nba_api`, one request per season, cached to `data/`). Fantasy points are
computed with any rule set in [sources/fantasy_points.py](sources/fantasy_points.py). No ESPN
login is needed. Learned methods are trained walk-forward: each season is predicted by a model
fit only on earlier seasons (cached in `data/checkpoints/`, so reruns are fast).

```
python -m evaluation.backtest                    # the Results table: 2023-24 to 2025-26, daily
python -m evaluation.backtest --seasons 2022-23 --methods transformer   # dev season
python -m evaluation.backtest --methods transformer "transformer seeds=0,1" lgbm
python -m evaluation.backtest --protocol weekly  # predict only on Mondays
python -m evaluation.backtest --scoring yahoo_default --seasons 2023-24 2024-25
python -m evaluation.backtest --methods "season avg" "shrink n=5 f=0.15" --all-formulas
python -m evaluation.backtest --adjust "ewma min h=5 prior=last season k=250"   # +opp/+b2b/+tm/+vegas
python -m evaluation.backtest --save data/preds.pkl   # keep every method's per-game predictions
```

| Option | Default | Meaning |
|---|---|---|
| `--seasons` | 2023-24 to 2025-26 | Test seasons; 2022-23 is the dev season |
| `--methods` | the Results table | Method names (see [Prediction Methods](#prediction-methods)) |
| `--all-formulas` | off | Add every hand-built formula |
| `--adjust` | none | Formulas to test with every adjustment |
| `--baseline` | `ewma min h=5 prior=last season k=250 +opp` | What the others are compared against |
| `--scoring` | `espn_standard` | Fantasy point rules |
| `--protocol` | `daily` | `daily` or `weekly` |
| `--pool-size` | 130 | Players per run day counted as roster-caliber |
| `--no-vegas` | off | Don't fetch missing Vegas lines |
| `--rebuild` | off | Recompute the cached rows |
| `--save PATH` | off | Pickle every method's per-game predictions |

### Protocol

Matchups are Monday–Sunday weeks. With `--protocol daily` (the default), the backtest is run on
**every day** of every week, the way the live tool is used. On each run day:

1. Each method sees **only games played before the run day**, plus last season for methods that use
   a prior. Opponent and back-to-back factors are refit from those same games.
2. It predicts every game the player has left through Sunday.
3. Vegas lines are only used for games ≤ 1 day ahead, about when lines are posted. Teammate absences
   only count if they are already visible: the teammate missed the team's last 2 games before the
   run day.

`--protocol weekly` runs only on Mondays and predicts the full week.

To separate **prediction quality** from schedule and injury luck, a player's predicted total sums
his predictions only over the games he **actually played** that week. A player is included in a run
if he has ≥ 5 earlier games this season and ≥ 1 remaining game that week. Injuries and rest days are
a separate problem, handled in the live tool by injury status.

### Metrics

| Metric | What it measures | Used for |
|---|---|---|
| **Rest-of-week MAE** | Mean absolute error of the predicted total over the player's remaining games that week. The main metric. | Add/drop decisions |
| **Bias** | Mean signed error of the same totals (negative = predicts too low). | Calibration |
| **Next-game MAE** | Absolute error on the player's very next game. | Start/sit decisions |
| **Rank** | Spearman correlation between predicted and actual points per game across all players in a run. | Ordering players |
| **Top-10** | Actual points per game of the method's top 10 streaming-pool picks per run, relative to the baseline method. | Picking pickups |

The **streaming pool** is everyone below the top 130 players by average so far (`--pool-size`,
130 = 10 teams × 13 roster spots), where pickups actually happen. Everyone above is
**roster-caliber**.

### Significance

Differences between methods are tested with a **paired bootstrap over weeks**. Weeks are resampled
2000 times with replacement, and each method's MAE is compared with the baseline's on the same
resampled weeks. Resampling whole weeks rather than individual players keeps correlated errors
(the same week's schedule and league-wide scoring) together. Results show the MAE difference with a
95% interval, and `*` marks intervals that exclude zero.

### Breakdowns

The report also splits errors by:

- **Days ahead:** per-game MAE for games 0–1, 2–3 and 4–6 days out.
- **Run day:** Monday to Sunday. Later run days have fewer games left, so their totals are smaller.
- **Player group:** roster-caliber vs streaming pool.
- **Experience:** games played before the run (5–14, 15–29, 30+).
- **Teammates out:** whether a teammate's absence was visible at run time.
- **Season:** checks whether the winner is stable from season to season.

Daily rest-of-week MAE is lower than weekly MAE just because later run days have fewer games left to
predict. Compare methods within one protocol, not across protocols.

### Results (test seasons 2023-24 to 2025-26, daily protocol, ESPN standard scoring)

148,981 player-runs (72 weeks × 7 run days), identical rows for every method. 2022-23 is left out
because it was the transformer's dev validation season. Every model predicts each season having
been trained only on earlier seasons (transformer: direct target + rotation + matchup encoders,
4 epochs, 1 seed). All rows come from one run of `python -m evaluation.backtest`. Comparisons are
against the best formula, `ewma min h=5 prior=last season k=250 +opp`; [95% CI] from a paired
bootstrap over weeks, \* = excludes 0.

| Method | Rest-of-week MAE | Bias | vs formula | Next-game MAE | Rank | Top-10 (pts/game) |
|---|---|---|---|---|---|---|
| **Transformer** (live default) | **13.87** | +0.11 | **−0.21 [−0.27, −0.15]\*** | **9.60** | 0.728 | 25.89 |
| Transformer + LightGBM average | 13.87 | +0.07 | −0.21 [−0.27, −0.15]\* | 9.60 | **0.729** | **25.92** |
| LightGBM | 13.97 | +0.02 | −0.11 [−0.17, −0.05]\* | 9.64 | 0.726 | 25.49 |
| **Formula** `ewma min h=5 prior=last season k=250 +opp` | 14.08 | −0.93 | — | 9.66 | 0.718 | 25.00 |
| `... +opp+tm b=0.25 pos=0` | 14.08 | −0.44 | −0.00 [−0.01, +0.01] | 9.66 | 0.719 | 25.12 |
| `... +opp+vegas a=0.5 bo=0.01` | 14.09 | −0.94 | +0.01 [+0.00, +0.01]\* | 9.66 | 0.718 | 24.71 |
| `min n=8 fm=0.20 fr=season` (`DEFAULT_METHOD`, the fallback) | 14.38 | −1.40 | +0.30 [+0.26, +0.35]\* | 9.78 | 0.709 | 24.35 |
| *Noise floor (estimate)*¹ | *≈ 12.3* | | | | |
| *Oracle that knows each game's actual minutes*¹ | *10.8* | | | | |

The transformer beats LightGBM by −0.10 [−0.13, −0.07]\* overall and in every season (2023-24
−0.11 [−0.17, −0.05]\*, 2024-25 −0.09 [−0.16, −0.03]\*, 2025-26 −0.10 [−0.15, −0.06]\*), at every
horizon (0-1, 2-3, 4-6 days ahead), for roster-caliber and streaming-pool players and at every
experience level, and has almost no bias. Averaging it with LightGBM adds nothing. The test gain
(−0.21) matches the dev single-seed result (−0.234), so the design chosen on 2022-23 held up.
LightGBM's gain over the formula is mostly a bias correction. Teammates-out and Vegas adjustments
don't improve MAE. Rank is the Spearman correlation between predicted and actual points per
game across the players in each run. Top-10 is the actual points per game of each method's top 10
streaming-pool picks per run: the transformer's pickups score about 0.9 points per game more than
the formula's.

¹ **Noise floor.** Some error can't be removed by any model: shooting luck, foul trouble,
blowouts. Estimated from consecutive-game differences within each player-season
($\mathrm{Var}(y_t - y_{t-1}) \approx 2\sigma^2$, since a player's true level changes slowly), a
perfect model would still have a rest-of-week MAE of about 12.3 (normal approximation,
$0.8\sqrt{n\sigma^2}$ per player-run) and a per-game RMSE of about 11.9. Both are approximate and
probably slightly high (real level changes between games count as noise). They are computed on
players with ≥ 10 other games in the season, slightly different rows from the table, where the
formula scores 14.14 and the transformer 13.93 (per-game RMSE 12.73 and 12.57; the minutes
oracle 10.5). Of the ~1.8 points between the formula and the floor, the models so far close ~0.2.
An oracle given actual minutes beats the floor, so most of the remaining error is minutes; the
predictable part of minutes (rotation, rest, returns from injury) is where the headroom is. The
live floor is higher: the backtest only scores games a player actually played, so surprise DNPs
aren't counted.

Full output, with breakdowns by days ahead, run day, player group, experience, teammates out
and season: `data/backtest_test_seasons.txt`; per-game predictions:
`data/backtest_preds_test_seasons.pkl`.

## TODO

Done (dev stage, 2 seeds each, logs in `data/nn_dev_*.txt`, chart in
`data/training_progress.png`):

- [x] Round 1 transformer variants, validated on 2022-23:
  - [x] Correct the best formula, pretrained, full fine-tuning (`1_residual`)
  - [x] Predict points directly (`2_direct`)
  - [x] No pretraining (`3_no_pretrain`)
  - [x] Frozen player encoder (`4_frozen`)
  - [x] Player encoder learning rate ×0.1 (`5_enc_lr_0.1`)
- [x] Encoder ablation (with option 1 as the player-encoder-only cell):
  - [x] + rotation encoder (`6_rotation`)
  - [x] + matchup encoder (`7_matchup`)
  - [x] + rotation + matchup encoders (`8_rotation_matchup`)
- [x] Email a results report with next steps

Next:

- [x] 5 seeds, paired bootstrap: direct + rotation + matchup (4 epochs)
      beats direct (3 epochs) by 0.020 week MAE, 95% CI [0.007, 0.033], ensemble -0.247 vs -0.227
- [x] Live support for the rotation and matchup encoders (`LiveTransformer`)
- [x] Choose the design and epoch count from the dev results: direct + rotation + matchup,
      4 epochs
- [x] Run the test seasons 2023-24 to 2025-26 and compare with LightGBM and the average
      (1 seed): transformer −0.21 vs formula, −0.10 [−0.13, −0.07] vs LightGBM
- [ ] Test seasons with 5 seeds (seed average); deferred, 1 seed is enough for the prototype
- [ ] Re-check the best formula's settings on 2015-16 to 2021-22 only (they were chosen on the
      test seasons)
- [x] Update the README results with the transformer (one "Results" table on the test seasons, with the noise floor)
- [ ] Model size and architecture sweep (never explored: every run so far is d=64, 3 layers,
      4 heads, 32-game history). On direct + rotation + matchup, dev stage, 5 seeds each, compared
      with the current -0.247 ensemble (`--save` and a paired comparison):
  * [ ] History length 64 vs 32 games (most promising: 32 games is under half a season)
  * [ ] Width d=128 and d=32 vs 64
  * [ ] 2 and 4 layers vs 3
  * [ ] Prerequisite: CLI flags for layers, heads and history length, and add them to the
        pretraining and final checkpoint names so files don't collide
- [ ] Pretrain the rotation and matchup encoders. Today they start from random weights at
      fine-tuning and only see 2015-16 onward, while the player encoder is pretrained on every
      season from 1996-97. Rebuild teammate sets and opponent games from the 1996-97+ box
      scores, add both encoders to the next-game pretraining task, and compare on dev (5 seeds,
      paired comparison) against the current -0.247 ensemble. Needs the encoders in the
      pretraining cache key
- [ ] Opponent roster encoder. The matchup encoder only sees the opponent's team totals over
      its last 10 games, so it lags injuries and trades and can't tell weak interior defense
      from weak perimeter defense. Reuse the rotation encoder on the opponent's team for each
      target game: each available opponent player's recent minutes, availability, position and
      per-minute blocks, steals, defensive rebounds and fouls, queried by the player state plus
      the game facts. Runs per target game (~3-4x the rotation encoder's work). Compare on dev
      with 5 seeds
- [x] Live transformer predictor (`--predictor transformer`): the default since the test seasons
      beat LightGBM; direct + rotation + matchup, 4 epochs
- [x] One evaluation script for every method (`evaluation/backtest.py`), methods behind one
      `Predictor` interface in `predictor/`; all test-season numbers reproduced, with top-10 now
      computed the same way for every method
- [x] Teammate positions in the rotation encoder (`tm-positions`): 13.939 vs 13.921 on dev, no gain
- [x] Team minutes budget (`minutes=budget`): 13.956 vs 13.921 on dev, no gain
