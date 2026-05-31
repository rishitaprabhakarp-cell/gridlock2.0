
import sys
from pathlib import Path

_scripts_dir = Path(__file__).resolve().parents[1]
if str(_scripts_dir) not in sys.path:
    sys.path.insert(0, str(_scripts_dir))
from _bootstrap import setup
setup()

from src.config import DATA_DIR, SUBMISSIONS_DIR, PROBES_DIR

DATA = DATA_DIR

from pathlib import Path

import pandas as pd


print("Loading data...")
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

# The test set is Day 49. Let's see if it's a direct copy of Day 48 or Day 42.
day_48 = train[train['day'] == 48][['geohash', 'timestamp', 'demand']].rename(columns={'demand': 'demand_day48'})
day_42 = train[train['day'] == 42][['geohash', 'timestamp', 'demand']].rename(columns={'demand': 'demand_day42'})

# Merge test data with the historical days
leak_check = test[['Index', 'geohash', 'timestamp']].copy()
leak_check = leak_check.merge(day_48, on=['geohash', 'timestamp'], how='left')
leak_check = leak_check.merge(day_42, on=['geohash', 'timestamp'], how='left')

print(f"Total rows in test set: {len(test)}")
print(f"Exact matches found in Day 48: {leak_check['demand_day48'].notna().sum()}")
print(f"Exact matches found in Day 42: {leak_check['demand_day42'].notna().sum()}")