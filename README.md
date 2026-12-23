# Walk or pitch to Bowser?

A Mario Superstar Baseball (Superstars Off) decision game and calculator, built from about 99,000 real Bowser plate appearances in Project Rio ranked and tournament games (2023–2026).

Play: https://vicklessfalcon.github.io/walk_or_pitch/

## Modes
- **Daily Play**: seven real Bowser spots (2 Easy, 2 Medium, 2 Hard, 1 Extreme; at most 2 from the same inning), the same for everyone each day. Walk him or pitch to him; you score when you match the model's best call. Copy your result to share it.
- **Calculator**: set the inning, score, outs, runners, chemistry, next hitter, stadium and skill level to see which choice gives up fewer runs and wins more.
- **Unlimited Play**: keep guessing on random real spots, at All, Easy, Medium, Hard or Extreme. Extreme = 7th inning or later, within 2 runs, the real pitcher made the other call, and the model's edge is over 1 win point.

## How it works
- Walk = walking him on purpose: a beaning (mostly first pitch) or four straight balls. Pitch = everything else.
- Separate models for each choice predict runs the rest of the inning (using each player's own level (lifetime Glicko: 1700+, 1500-1699, 1400-1499, under 1400), both teams' stars, and whether the on-deck hitter is the captain). Win chance comes from those runs: the real spread of runs for that choice at those outs and bases, shifted to the model's expected runs, scored with a win-expectancy table by inning, score, outs and bases. That keeps the variance (a bases-loaded walk always scores a run) without crediting walks for who tends to issue them. Skill tiers use lifetime Glicko ratings.
- The best call is decided by win chance; toss-ups are within 0.5 points. Levels: Easy over 3 win points, Medium 1.5 to 3, Hard 0.5 to 1.5.

## Files
- `index.html`: the whole site (no build step).
- `site_model.json`: model coefficients and win-expectancy table.
- `site_model_v2.json`: the model Daily #1 to #3 are scored with (shared dailies never change).
- `site_model_day1.json`: the earlier model Daily #1 was picked with (kept for reference). Daily #1 keeps its 7 spots but is scored with the current model.
- `site_spots.json`: all ~99,000 real Bowser plate appearances, used in Daily and Unlimited Play.
- `analysis/build.py`, `analysis/fit.py`: dataset and model scripts (run against the Project Rio data copy).
