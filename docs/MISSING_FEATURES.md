# Features: added and missing

February 2026. 56 features plus 3 meta-features from stacking.

## Added in phase 1

**Momentum.** Points from the last 2 and 3 matches: `home_form_last2`, `home_form_last3`,
`away_form_last2`, `away_form_last3`. They catch a change of trend early.

**Consistency.** `home_consistency` and `away_consistency`, the standard deviation of the
points in the last 5 matches. Steady teams are easier to predict.

**Head-to-head.** From the last 10 meetings, across seasons:

```python
h2h_matches, h2h_home_wins, h2h_away_wins, h2h_draws
h2h_home_win_rate, h2h_draw_rate
h2h_home_goals_avg, h2h_away_goals_avg
```

**Poisson.** Computed inside the loop, from earlier matches only:

```python
pois_home_p0, pois_home_p1              # P(home team scores 0 / 1)
pois_away_p0, pois_away_p1              # P(away team scores 0 / 1)
pois_draw_prob                          # Σ P(home=k) × P(away=k)
expected_total_goals                    # home_avg + away_avg
```

**Goals.** Attack and defence:

```python
home/away_goals_per_game                # scored per match
home/away_conceded_per_game             # conceded per match
home/away_avg_goals_last5               # scored, average of the last 5
home/away_avg_conceded_last5            # conceded, average of the last 5
```

**Draw rates.** `home_draw_rate`, `away_draw_rate` and their average, `combined_draw_rate`.

**ELO with a changing K.** 20 for a one-goal difference, 30 for two, 35 and up for three
or more. Teams are pulled 25% towards 1500 at the start of a season.

## Added in phase 2

**Days of rest.** `home_days_rest`, `away_days_rest`, `rest_diff`. A team that played three
days ago is more tired than one that had a week off.

**Venue split.** Some teams are strong at home and weak away:

```python
home_home_ppg               # points per game of the home team, home matches only
home_home_gd_per_game       # goal difference
home_home_goals_per_game    # scored
home_home_conceded_per_game # conceded
away_away_ppg               # the same for the away team, away matches only
away_away_gd_per_game
away_away_goals_per_game
away_away_conceded_per_game
venue_ppg_diff              # home_home_ppg - away_away_ppg
```

**Meta-features.** `pred_home_goals`, `pred_away_goals` and `pred_total_goals`. The goal
models run first, and the result and over 2.5 models use their predictions.

## Missing data

| | Expected gain | Why it is missing |
|---|---|---|
| Injuries and suspensions | +3-5% | Not in the free SportMonks plan. Better used next to the model as live information than as a feature |
| Expected goals and shots | +2-3% | No data source so far. Understat and FBref are worth a look |
| Weather | +0.5-1% | Needs another API for little gain |
