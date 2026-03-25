import requests
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ================================
# API SETUP
# ================================
API_KEY = "4e017858fdmshbdbf081c1fc37eap197a30jsn27936ac6afc1"
HEADERS = {
    "X-RapidAPI-Key": API_KEY,
    "X-RapidAPI-Host": "cricbuzz-cricket.p.rapidapi.com"
}
BASE = "https://cricbuzz-cricket.p.rapidapi.com"

# ================================
# IPL 2026 TEAM STATS
# (Based on IPL 2025 final standings)
# ================================
TEAM_STATS = {
    "Royal Challengers Bengaluru": {
        "form": 0.72, "batting_sr": 158.0, "bowling_eco": 8.2
    },
    "Punjab Kings": {
        "form": 0.68, "batting_sr": 155.0, "bowling_eco": 8.5
    },
    "Mumbai Indians": {
        "form": 0.60, "batting_sr": 153.0, "bowling_eco": 8.8
    },
    "Chennai Super Kings": {
        "form": 0.58, "batting_sr": 148.0, "bowling_eco": 8.6
    },
    "Kolkata Knight Riders": {
        "form": 0.55, "batting_sr": 150.0, "bowling_eco": 8.9
    },
    "Sunrisers Hyderabad": {
        "form": 0.58, "batting_sr": 155.0, "bowling_eco": 9.1
    },
    "Rajasthan Royals": {
        "form": 0.55, "batting_sr": 152.0, "bowling_eco": 8.7
    },
    "Gujarat Titans": {
        "form": 0.56, "batting_sr": 149.0, "bowling_eco": 8.4
    },
    "Delhi Capitals": {
        "form": 0.50, "batting_sr": 147.0, "bowling_eco": 9.0
    },
    "Lucknow Super Giants": {
        "form": 0.52, "batting_sr": 148.0, "bowling_eco": 8.8
    }
}

# ================================
# HEAD TO HEAD RECORDS
# ================================
H2H = {
    ("Royal Challengers Bengaluru", "Sunrisers Hyderabad"): 0.54,
    ("Royal Challengers Bengaluru", "Punjab Kings"): 0.58,
    ("Mumbai Indians", "Kolkata Knight Riders"): 0.56,
    ("Mumbai Indians", "Chennai Super Kings"): 0.55,
    ("Rajasthan Royals", "Chennai Super Kings"): 0.52,
    ("Punjab Kings", "Gujarat Titans"): 0.53,
    ("Kolkata Knight Riders", "Sunrisers Hyderabad"): 0.51,
    ("Delhi Capitals", "Lucknow Super Giants"): 0.49,
}

def get_h2h(team1, team2):
    if (team1, team2) in H2H:
        return H2H[(team1, team2)]
    elif (team2, team1) in H2H:
        return 1 - H2H[(team2, team1)]
    return 0.50

# ================================
# GET LIVE IPL MATCHES
# ================================
def get_live_matches():
    print("🔍 Checking live IPL 2026 matches...")
    try:
        url = f"{BASE}/matches/v1/live"
        r = requests.get(url, headers=HEADERS, timeout=10)
        data = r.json()
        matches = []
        for tm in data.get('typeMatches', []):
            for sm in tm.get('seriesMatches', []):
                sw = sm.get('seriesAdWrapper', {})
                if 'IPL' in sw.get('seriesName', ''):
                    for m in sw.get('matches', []):
                        info = m.get('matchInfo', {})
                        matches.append({
                            'id':     info.get('matchId'),
                            'desc':   info.get('matchDesc'),
                            'team1':  info.get('team1',{}).get('teamName'),
                            'team2':  info.get('team2',{}).get('teamName'),
                            'venue':  info.get('venueInfo',{}).get('ground'),
                            'status': info.get('status')
                        })
        return matches
    except Exception as e:
        print(f"⚠️ API Error: {e}")
        return []

# ================================
# PREDICT MATCH (FIXED FORMULA)
# ================================
def predict_match(team1, team2, toss_winner=None,
                  toss_decision=None):

    t1 = TEAM_STATS.get(team1, {
        "form": 0.50,
        "batting_sr": 150.0,
        "bowling_eco": 8.8
    })
    t2 = TEAM_STATS.get(team2, {
        "form": 0.50,
        "batting_sr": 150.0,
        "bowling_eco": 8.8
    })

    # H2H
    h2h = get_h2h(team1, team2)

    # Toss (only matters if announced)
    if toss_winner and toss_decision:
        toss_score = 0.03 if toss_winner == team1 else -0.03
    else:
        toss_score = 0.0

    # ✅ FIXED BALANCED FORMULA
    form_score    = (t1['form'] - t2['form']) * 0.35
    h2h_score     = (h2h - 0.50) * 0.25
    batting_score = (t1['batting_sr'] - t2['batting_sr']) / 50 * 0.20
    bowling_score = (t2['bowling_eco'] - t1['bowling_eco']) / 3 * 0.15

    total = form_score + h2h_score + batting_score + bowling_score + toss_score

    # ✅ REALISTIC probability (never below 35% or above 65%)
    t1_prob = 0.50 + (total * 0.80)
    t1_prob = max(0.35, min(0.65, t1_prob))
    t2_prob = 1 - t1_prob

    return round(t1_prob, 3), round(t2_prob, 3)

# ================================
# PRINT PREDICTION
# ================================
def print_prediction(team1, team2, venue,
                     toss_winner=None, toss_decision=None):
    p1, p2 = predict_match(team1, team2, toss_winner, toss_decision)
    winner = team1 if p1 > p2 else team2

    if max(p1, p2) > 0.62:
        conf = "HIGH 🟢"
    elif max(p1, p2) > 0.55:
        conf = "MEDIUM 🟡"
    else:
        conf = "LOW 🔴 (Toss Up)"

    print(f"\n  🏏 {team1}")
    print(f"     vs {team2}")
    print(f"  📍 {venue}")
    if toss_winner:
        print(f"  🪙 Toss: {toss_winner} chose to {toss_decision}")
    print(f"  {'─'*45}")
    print(f"  {team1[:20]}: {p1*100:.1f}%")
    print(f"  {team2[:20]}: {p2*100:.1f}%")
    print(f"  🏆 WINNER: {winner}")
    print(f"  Confidence: {conf}")
    print(f"  {'─'*45}")

# ================================
# MAIN
# ================================
print("\n" + "="*52)
print("  🏏 IPL 2026 MATCH PREDICTOR")
print("  📅 Season starts March 28, 2026")
print("="*52)

# Check live matches
live = get_live_matches()
if live:
    print(f"\n✅ {len(live)} LIVE IPL MATCH(ES) FOUND!\n")
    for m in live:
        print_prediction(
            m['team1'], m['team2'], m['venue']
        )
else:
    print("\n📅 No live matches right now.")
    print("🗓️  IPL 2026 starts March 28!\n")

# ================================
# OPENING WEEK PREDICTIONS
# ================================
print("\n" + "="*52)
print("  📊 IPL 2026 OPENING WEEK PREDICTIONS")
print("  ⚠️  Toss not yet known — pre-match estimate")
print("="*52)

upcoming = [
    (
        "Royal Challengers Bengaluru",
        "Sunrisers Hyderabad",
        "M Chinnaswamy Stadium, Bengaluru"
    ),
    (
        "Mumbai Indians",
        "Kolkata Knight Riders",
        "Wankhede Stadium, Mumbai"
    ),
    (
        "Rajasthan Royals",
        "Chennai Super Kings",
        "Sawai Mansingh Stadium, Jaipur"
    ),
    (
        "Punjab Kings",
        "Gujarat Titans",
        "Punjab Cricket Association Stadium"
    ),
]

for t1, t2, venue in upcoming:
    print_prediction(t1, t2, venue)

# ================================
# HOW TO USE ON MATCH DAY
# ================================
print("\n" + "="*52)
print("  💡 HOW TO USE ON MATCH DAY")
print("="*52)
print("""
  1hr before match — add toss result:

  print_prediction(
      team1 = "Mumbai Indians",
      team2 = "Chennai Super Kings",
      venue = "Wankhede Stadium",
      toss_winner    = "Mumbai Indians",
      toss_decision  = "bat"
  )
""")
print("✅ Update TEAM_STATS weekly for best accuracy!")
print("="*52)