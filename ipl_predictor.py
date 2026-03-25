import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ================================
# STEP 1: LOAD BOTH FILES
# ================================
matches = pd.read_csv('matches.csv')
deliveries = pd.read_csv('deliveries.csv')

print("✅ Matches loaded:", matches.shape)
print("✅ Deliveries loaded:", deliveries.shape)

# Fix team names
team_mapping = {
    'Delhi Daredevils': 'Delhi Capitals',
    'Kings XX Punjab': 'Punjab Kings',
    'Kings XI Punjab': 'Punjab Kings',
    'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
    'Rising Pune Supergiant': 'Rising Pune Supergiants',
}
for col in ['team1','team2','winner','toss_winner']:
    matches[col] = matches[col].replace(team_mapping)
for col in ['batting_team','bowling_team']:
    deliveries[col] = deliveries[col].replace(team_mapping)

# Fix season
matches['season'] = matches['season'].replace({
    '2007/08':'2008','2009/10':'2010','2020/21':'2020'
})
matches['season'] = matches['season'].astype(int)
matches = matches.dropna(subset=['winner']).reset_index(drop=True)

# ================================
# STEP 2: BUILD PLAYER STATS
# ================================
print("\n⏳ Building player statistics...")

# Merge deliveries with match info
del_merged = deliveries.merge(
    matches[['id','season']], 
    left_on='match_id', 
    right_on='id'
)

# --- Batsman stats per season ---
batsman_stats = del_merged.groupby(
    ['season','batter']
).agg(
    runs=('batsman_runs','sum'),
    balls=('ball','count'),
    matches=('match_id','nunique')
).reset_index()
batsman_stats['strike_rate'] = (
    batsman_stats['runs'] / batsman_stats['balls'] * 100
).round(2)
batsman_stats['avg_runs_per_match'] = (
    batsman_stats['runs'] / batsman_stats['matches']
).round(2)

# --- Bowler stats per season ---
bowler_stats = del_merged.groupby(
    ['season','bowler']
).agg(
    wickets=('is_wicket','sum'),
    runs_given=('total_runs','sum'),
    balls=('ball','count'),
    matches=('match_id','nunique')
).reset_index()
bowler_stats['economy'] = (
    bowler_stats['runs_given'] / 
    bowler_stats['balls'] * 6
).round(2)
bowler_stats['wickets_per_match'] = (
    bowler_stats['wickets'] / 
    bowler_stats['matches']
).round(2)

print("✅ Player stats built!")

# ================================
# STEP 3: TEAM STRENGTH PER SEASON
# ================================
print("⏳ Calculating team strengths...")

def get_team_batting_strength(team, season, batsman_stats):
    """Average strike rate of team's top batsmen"""
    prev_season = season - 1
    stats = batsman_stats[batsman_stats['season'] == prev_season]
    # Get deliveries for this team in previous season
    team_batsmen = del_merged[
        (del_merged['batting_team'] == team) & 
        (del_merged['season'] == prev_season)
    ]['batter'].unique()
    
    team_stats = stats[stats['batter'].isin(team_batsmen)]
    if len(team_stats) == 0:
        return 125.0  # Default strike rate
    
    top5 = team_stats.nlargest(5, 'runs')
    return top5['strike_rate'].mean()

def get_team_bowling_strength(team, season, bowler_stats):
    """Average economy of team's top bowlers"""
    prev_season = season - 1
    stats = bowler_stats[bowler_stats['season'] == prev_season]
    team_bowlers = del_merged[
        (del_merged['bowling_team'] == team) & 
        (del_merged['season'] == prev_season)
    ]['bowler'].unique()
    
    team_stats = stats[stats['bowler'].isin(team_bowlers)]
    if len(team_stats) == 0:
        return 8.0  # Default economy
    
    top5 = team_stats.nlargest(5, 'wickets')
    return top5['economy'].mean()

# ================================
# STEP 4: BUILD FULL FEATURE SET
# ================================
print("⏳ Building full feature matrix (2-3 mins)...")

def get_recent_form(matches, team, match_idx, n=8):
    past = matches.iloc[:match_idx]
    team_matches = past[
        (past['team1']==team) | (past['team2']==team)
    ].tail(n)
    if len(team_matches) == 0:
        return 0.5
    weights = np.linspace(0.5, 1.0, len(team_matches))
    wins = (team_matches['winner']==team).astype(int).values
    return np.average(wins, weights=weights)

def get_h2h(matches, team1, team2, match_idx):
    past = matches.iloc[:match_idx]
    h2h = past[
        ((past['team1']==team1)&(past['team2']==team2))|
        ((past['team1']==team2)&(past['team2']==team1))
    ].tail(10)
    if len(h2h) == 0:
        return 0.5
    return (h2h['winner']==team1).sum() / len(h2h)

def get_venue_form(matches, team, venue, match_idx):
    past = matches.iloc[:match_idx]
    vm = past[
        ((past['team1']==team)|(past['team2']==team)) &
        (past['venue']==venue)
    ]
    if len(vm) < 2:
        return 0.5
    return (vm['winner']==team).sum() / len(vm)

rows = []
for idx, row in matches.iterrows():
    t1, t2 = row['team1'], row['team2']
    season = row['season']
    venue = row['venue']

    # Form features
    t1_form = get_recent_form(matches, t1, idx)
    t2_form = get_recent_form(matches, t2, idx)
    h2h = get_h2h(matches, t1, t2, idx)
    t1_venue = get_venue_form(matches, t1, venue, idx)
    t2_venue = get_venue_form(matches, t2, venue, idx)

    # Player strength features
    t1_batting = get_team_batting_strength(t1, season, batsman_stats)
    t2_batting = get_team_batting_strength(t2, season, batsman_stats)
    t1_bowling = get_team_bowling_strength(t1, season, bowler_stats)
    t2_bowling = get_team_bowling_strength(t2, season, bowler_stats)

    # Toss
    toss_won = 1 if row['toss_winner'] == t1 else 0
    bat_first = 1 if row['toss_decision'] == 'bat' else 0

    rows.append({
        # Form
        'form_diff':      t1_form - t2_form,
        'h2h':            h2h,
        'venue_diff':     t1_venue - t2_venue,
        't1_form':        t1_form,
        't2_form':        t2_form,
        # Player strength
        'batting_diff':   t1_batting - t2_batting,
        'bowling_diff':   t2_bowling - t1_bowling,  # Lower economy = better
        't1_batting':     t1_batting,
        't2_batting':     t2_batting,
        't1_bowling':     t1_bowling,
        't2_bowling':     t2_bowling,
        # Match context
        'toss_won':       toss_won,
        'bat_first':      bat_first,
        'is_playoff':     1 if row['match_type'] != 'League' else 0,
        # Target
        'winner':         1 if row['winner'] == t1 else 0
    })

df = pd.DataFrame(rows)
print("✅ Full feature matrix built!")

# ================================
# STEP 5: TRAIN MODELS
# ================================
feature_cols = [
    'form_diff','h2h','venue_diff','t1_form','t2_form',
    'batting_diff','bowling_diff','t1_batting','t2_batting',
    't1_bowling','t2_bowling','toss_won','bat_first','is_playoff'
]

X = df[feature_cols]
y = df['winner']

split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Random Forest
rf = RandomForestClassifier(
    n_estimators=500, max_depth=6,
    min_samples_split=15,
    min_samples_leaf=5,
    random_state=42
)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

# Gradient Boosting
gb = GradientBoostingClassifier(
    n_estimators=300, max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    random_state=42
)
gb.fit(X_train, y_train)
gb_acc = accuracy_score(y_test, gb.predict(X_test))

print(f"\n{'='*45}")
print(f"🎯 Random Forest Accuracy:     {rf_acc*100:.1f}%")
print(f"🎯 Gradient Boosting Accuracy: {gb_acc*100:.1f}%")

best = rf if rf_acc > gb_acc else gb
best_name = "Random Forest" if rf_acc > gb_acc else "Gradient Boosting"
print(f"🏆 Best Model: {best_name}")

# Feature importance
print(f"\n🔑 WHAT MATTERS MOST:")
for f, i in sorted(zip(feature_cols, best.feature_importances_),
                   key=lambda x: x[1], reverse=True)[:8]:
    bar = '█' * int(i * 100)
    print(f"  {f:15} {i*100:.1f}%  {bar}")

# ================================
# STEP 6: PREDICT TODAY'S MATCH
# ================================
print(f"\n{'='*45}")
print("🏏 PREDICT ANY MATCH")
print(f"{'='*45}")
print("Edit these values for today's match:\n")

# ⬇️ CHANGE THESE VALUES FOR EACH MATCH
team1_name = "Mumbai Indians"
team2_name = "Chennai Super Kings"

new_match = pd.DataFrame([{
    'form_diff':    0.10,   # team1 recent form - team2 recent form
    'h2h':          0.52,   # team1 H2H win % vs team2
    'venue_diff':   0.20,   # team1 venue win% - team2 venue win%
    't1_form':      0.60,   # team1 last 8 match win %
    't2_form':      0.50,   # team2 last 8 match win %
    'batting_diff': 5.0,    # team1 SR - team2 SR
    'bowling_diff': 0.5,    # team2 eco - team1 eco (positive = team1 better)
    't1_batting':   130.0,  # team1 avg strike rate
    't2_batting':   125.0,  # team2 avg strike rate
    't1_bowling':   7.5,    # team1 avg economy
    't2_bowling':   8.0,    # team2 avg economy
    'toss_won':     1,      # 1 = team1 won toss
    'bat_first':    0,      # 1 = chose bat, 0 = chose field
    'is_playoff':   0       # 1 = playoff match
}])

proba = best.predict_proba(new_match)[0]
print(f"  {team1_name} Win:  {proba[1]*100:.1f}%")
print(f"  {team2_name} Win:  {proba[0]*100:.1f}%")
print(f"\n  🏆 PREDICTION: "
      f"{'**'+team1_name+'**' if proba[1]>0.5 else '**'+team2_name+'**'} WINS!")
print(f"\n  Confidence: "
      f"{'HIGH 🟢' if max(proba)>0.65 else 'MEDIUM 🟡' if max(proba)>0.55 else 'LOW 🔴'}")
print("\n✅ Done!")