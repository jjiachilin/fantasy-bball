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

Train the LightGBM projection model once (and again after adding a new season of data):
```
python gbm_model.py --save-live      # saves data/gbm_live_espn_standard.txt
```

Run the script
```
python optimize_lineup.py                        # LightGBM projections (default)
python optimize_lineup.py --predictor handbuilt  # hand-built DEFAULT_METHOD instead
```
Projections use the LightGBM model ([live_gbm.py](live_gbm.py)), the best method in the backtest.
It reads this season's box scores from NBA.com (via `nba_api`, cached once a day) and builds the
same features it was trained on, predicting each upcoming game separately (opponent, back-to-back,
days ahead). Players it can't match to NBA.com by name, or with fewer than 5 games, and every
player if the model file or NBA.com is unavailable, fall back to `DEFAULT_METHOD`. Vegas lines are
not used live. For custom scoring, each player's predictions are scaled by the ratio of his ESPN
league points to ESPN-standard points this season.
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
[scoring.py](scoring.py) and are looked up by name with `get_method(name)`. Fantasy point rules
(ESPN standard, Yahoo default, ...) are in [fantasy_points.py](fantasy_points.py), separate from the
methods. The live tool uses LightGBM (below) and falls back to `DEFAULT_METHOD` (currently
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

### LightGBM model ([gbm_model.py](gbm_model.py))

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
python gbm_model.py                       # daily protocol, direct mode
python gbm_model.py --mode residual       # learn a correction on top of the baseline
python gbm_model.py --save-live           # train on every season, save for optimize_lineup.py
```

### Transformer player encoder ([transformer_model.py](transformer_model.py))

A neural model built from encoders, each reading a raw sequence instead of hand-made summaries.

- **Player encoder (always on):** each of a player's past games is a **token**: his z-scored box
  score (minutes, points, rebounds, assists, steals, blocks, turnovers, shooting, fouls,
  plus-minus, fantasy points) plus flags for home, win, back-to-back, the first game of a season,
  a team change and the days since his previous game. A 3-layer causal transformer (d=64, 4
  heads) reads his last 32 games before the run day, crossing into earlier seasons.
- **Rotation encoder (`--rotation`):** attention over his current teammates: everyone who played
  in the team's last 10 games this season before the run day and is still on the team, up to 16.
  For each teammate it uses recent minutes and points, rebounds and assists, whether he played
  the last team game, the share of the last 5 he played, his current missed-games streak, and days
  since his last game. The player's encoder state is the query.
- **Matchup encoder (`--matchup`):** attention over the opponent's last 10 games this season
  before the run day: fantasy points, points, rebounds, assists and 3s allowed, pace, its own
  fantasy output, win, home, and days before the run day. The query is the player's state plus the
  target game's facts, so it gives one output per target game.
- **Head:** the encoder outputs plus the target game's facts (days ahead, days since last game,
  home, back-to-back, opponent factor, Vegas lines ≤ 1 day ahead, teammates out, season and
  last-season averages, position). By default it predicts a **correction to the best hand-built
  method**; its last layer starts at zero, so the untrained model equals that method.
  `--target direct` predicts points instead.

**Training a model** uses only seasons before the one it predicts:

1. **Pretraining:** on every career game log from 1996-97 up to the last allowed season, each
   position of the player encoder predicts the player's next game (box scores only).
2. **Fine-tuning:** on the daily-protocol rows from gbm_model.py, 2015-16 up to the last allowed
   season, for a fixed number of epochs. No validation split and no refit.

**Two stages**, so the test seasons are only used once:

- `--stage dev`: train through 2021-22 and validate on 2022-23 after every epoch (per-game RMSE
  and rest-of-week MAE vs the best formula). The design (target, pretraining, encoder learning
  rate, which encoders) and the number of epochs are chosen here, averaged over seeds.
- `--stage final`: for each test season 2023-24 to 2025-26, train the chosen design on every
  earlier season, predict the season, and report against the baseline, LightGBM and their
  average on identical rows.

```
python gbm_model.py                                    # first: saves LightGBM predictions
python transformer_model.py --stage dev --seeds 0 1    # one dev variant (~12-25 min on CPU)
python transformer_model.py --stage dev --rotation --matchup --seeds 0 1
python transformer_model.py --stage final --epochs 3 --seeds 0 1
python plot_training.py                                # chart of every data/nn_dev_*.txt log
```

## Backtesting Methodology

[backtest.py](backtest.py) evaluates every method on past NBA seasons. It is **league-agnostic**:
game logs come from public NBA box scores (stats.nba.com via `nba_api`, one request per season,
cached to `data/`). Fantasy points are computed with any rule set in
[fantasy_points.py](fantasy_points.py). No ESPN login is needed.

```
python backtest.py                                       # daily protocol, 2022-23 to 2025-26
python backtest.py --protocol weekly                     # predict only on Mondays
python backtest.py --scoring yahoo_default --seasons 2023-24 2024-25
python backtest.py --methods "season avg" "shrink n=5 f=0.15"
python backtest.py --adjust "ewma min h=5 prior=last season k=250"   # test +opp/+b2b/+tm/+vegas on these
```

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

### Latest results (daily protocol, 2022-23 to 2025-26, ESPN standard scoring)

197,543 player-runs (96 weeks × 7 run days). Comparisons are against the current default, `min n=8 fm=0.20 fr=season`.

| Method | Rest-of-week MAE | Bias | vs default | Next-game MAE | Top-10 vs default |
|---|---|---|---|---|---|
| LightGBM | **13.98** | −0.02 | −0.40\* | **9.64** | **+0.81** |
| `ewma min h=5 prior=last season k=250 +opp` | 14.09 | −0.93 | −0.29\* | 9.66 | +0.63 |
| `... +opp+tm b=0.25 pos=0` | 14.09 | −0.44 | −0.29\* | 9.67 | +0.79 |
| `... +opp+vegas a=0.5 bo=0.01` | 14.10 | −0.92 | −0.27\* | 9.67 | +0.38 |
| `min n=8 fm=0.20 fr=season` (current default) | 14.38 | | — | 9.77 | — |

The rankings are stable across all four seasons. Teammates-out and Vegas adjustments don't improve
MAE. LightGBM's gain over the best hand-built method (−0.11\* rest-of-week) is mostly a bias
correction. Full output is in `data/backtest_daily.txt` and `data/gbm_daily.txt`.

## TODO

Running now (dev stage, 2 seeds each, logs in `data/nn_dev_*.txt`, chart in
`data/training_progress.png`):

- [ ] Round 1 transformer variants, validated on 2022-23:
  - [x] Correct the best formula, pretrained, full fine-tuning (`1_residual`)
  - [ ] Predict points directly (`2_direct`)
  - [ ] No pretraining (`3_no_pretrain`)
  - [ ] Frozen player encoder (`4_frozen`)
  - [ ] Player encoder learning rate ×0.1 (`5_enc_lr_0.1`)
- [ ] Encoder ablation (with option 1 as the player-encoder-only cell):
  - [ ] + rotation encoder (`6_rotation`)
  - [ ] + matchup encoder (`7_matchup`)
  - [ ] + rotation + matchup encoders (`8_rotation_matchup`)
- [ ] Email a results report with next steps

Next:

- [ ] Choose the design and epoch count from the dev results (seed-averaged rest-of-week MAE)
- [ ] Run `--stage final` on 2023-24 to 2025-26 and compare with LightGBM and the average
- [ ] Re-check the best formula's settings on 2015-16 to 2021-22 only (they were chosen on the
      test seasons)
- [ ] Update "Latest results" with the transformer
