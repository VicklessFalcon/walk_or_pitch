# Walk or pitch to Bowser (Stars Off): dataset of non-captain Bowser PAs with the pitcher's choice and outcomes.
# walk = PA ends in HBP (any count; nearly always on purpose) or a 4-pitch walk. pitch = everything else.
import sys; sys.path.insert(0, '/mnt/project-files/rio_clean'); import rio
import pandas as pd, numpy as np
src = open('/mnt/project-files/stars_off/leadoff/leadoff.py').read().split('# ---------- per PA ----------')[0]
src = src.replace("sys.argv[1] if len(sys.argv) > 1 else 'stars_off'", "'stars_off'").replace(
    "e.pa_end, e.result_of_ab", "e.pa_end, e.result_of_ab, e.chem_links_ob chem, e.bat_score bs, e.fld_score fs, e.bat_char bc, e.bat_captain cap, e.in_strikezone::int z, e.bat_stars bst, e.fld_stars fst")
exec(src)
e['pa_id'] = (e.groupby(['game_id', 'hk']).pa_end.shift(1).fillna(1).astype(bool)).cumsum()
first = e.groupby('pa_id').head(1).set_index('pa_id')
agg = e.groupby('pa_id').agg(np_=('val', 'size'), res=('result_of_ab', 'last'), ended=('pa_end', 'max'))
P = first.join(agg)
P = P[(P.bc == 'Bowser') & (P.ended == 1)].copy()
P['capt'] = P.cap.astype(int)
P['walk'] = ((P.res == 3) | ((P.res == 2) & (P.np_ == 4))).astype(int)
g = rio.q("select game_id, stadium_id, away_id, home_id, winner, away, home from games where mode='stars_off'").set_index('game_id')
P = P.join(g, on='game_id')
P['won'] = np.where(P.half_inning == 0, P.winner == P.away, P.winner == P.home).astype(int)
# next batter in the order (by roster slot) and his speed etc.
bx = rio.q("select cgs_id, game_id, team_id, roster_loc, char, captain::int ncap from box where mode='stars_off'")
P = P.merge(bx[['cgs_id', 'roster_loc']].rename(columns={'cgs_id': 'bat_id'}), on='bat_id', how='left').set_index(P.index)
nx = bx.assign(roster_loc=(bx.roster_loc - 1) % 9).rename(columns={'char': 'next', 'team_id': 'half_inning'})[['game_id', 'half_inning', 'roster_loc', 'next', 'ncap']]
P = P.reset_index().merge(nx, on=['game_id', 'half_inning', 'roster_loc'], how='left').set_index('pa_id')
P['next'] = P['next'].where(~P['next'].fillna('').str.startswith('Magikoopa'), 'Magikoopa')
gl = pd.read_csv('/mnt/project-files/stars_off/glicko/glicko_lifetime.csv').set_index('u').rating
P['skill'] = (P.bu.map(gl).fillna(1500) - P.pu.map(gl).fillna(1500)) / 100
P['diff'] = (P.bs - P.fs).clip(-6, 6)
P['inn'] = P.inning.clip(upper=9)
# runner characters on 1st/2nd/3rd at the start of the PA (Dec 21, for the scorebug)
rn = rio.q("""select e.game_id, e.event_num, r1.char c1, r2.char c2, r3.char c3 from events e
 left join runners r1 on r1.runner_id = e.runner_1 left join runners r2 on r2.runner_id = e.runner_2 left join runners r3 on r3.runner_id = e.runner_3
 where e.mode = 'stars_off' and e.bat_char = 'Bowser'""")
P = P.reset_index().merge(rn, on=['game_id', 'event_num'], how='left').set_index('pa_id')
for b, c in [(1, 'c1'), (2, 'c2'), (4, 'c3')]: P[c] = P[c].where(P.bases.astype(int) & b > 0)
P[['game_id', 'inn', 'half_inning', 'outs', 'bases', 'chem', 'diff', 'next', 'stadium_id', 'skill', 'walk', 'rte', 'won', 'capt', 'bu', 'pu', 'np_', 'res', 'c1', 'c2', 'c3', 'bst', 'fst', 'ncap']].to_csv(
    '/mnt/project-files/stars_off/walk_or_pitch/bowser_pa.csv')
# generic win expectancy for every PA start (all batters) for the baseline
A = e.groupby('pa_id').head(1)[['game_id', 'inning', 'half_inning', 'outs', 'bases', 'bs', 'fs']].copy()
A = A.join(g[['winner', 'away', 'home']], on='game_id')
A['won'] = np.where(A.half_inning == 0, A.winner == A.away, A.winner == A.home).astype(int)
A['diff'] = (A.bs - A.fs).clip(-6, 6); A['inn'] = A.inning.clip(upper=9)
A.groupby(['inn', 'half_inning', 'diff', 'outs', 'bases']).won.agg(['size', 'sum']).reset_index().to_csv('/mnt/project-files/stars_off/walk_or_pitch/we_counts.csv', index=False)
print('Bowser PAs', len(P), 'walk share', P.walk.mean().round(3), 'rte walk/pitch', P.groupby('walk').rte.mean().round(3).to_dict(), 'won', P.groupby('walk').won.mean().round(3).to_dict())
print(P.next.value_counts().head(15).to_dict())
