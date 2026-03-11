"""
00a_download_uiuc.py
Crawls the UIUC Airfoil Database and downloads ALL airfoils automatically.
"""

import os
import time
import requests
from html.parser import HTMLParser

OUT_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"
os.makedirs(OUT_DIR, exist_ok=True)

COORD_PAGE = "https://m-selig.ae.illinois.edu/ads/coord_database.html"
BASE_URL   = "https://m-selig.ae.illinois.edu/ads/coord_seligFmt"

class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.dat_files = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            for attr, val in attrs:
                if attr == 'href' and val and val.endswith('.dat'):
                    fname = val.split('/')[-1]
                    self.dat_files.append(fname)

print("🔍 Crawling UIUC database for all airfoil filenames...")
try:
    r = requests.get(COORD_PAGE, timeout=30)
    parser = LinkParser()
    parser.feed(r.text)
    all_files = list(dict.fromkeys(parser.dat_files))
    print(f"✅ Found {len(all_files)} airfoils on UIUC database\n")
except Exception as e:
    print(f"❌ Failed to crawl UIUC page: {e}")
    exit(1)

success = 0
failed  = 0
skipped = 0

for fname in all_files:
    out_path = os.path.join(OUT_DIR, fname)

    if os.path.exists(out_path):
        skipped += 1
        continue

    url = f"{BASE_URL}/{fname}"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200 and len(r.text) > 50:
            with open(out_path, 'w') as f:
                f.write(r.text)
            success += 1
            if success % 100 == 0:
                print(f"  ✅ Downloaded {success} airfoils...")
        else:
            failed += 1
    except Exception as e:
        failed += 1

    time.sleep(0.05)

print(f"\n✅ Done!")
print(f"  Downloaded:              {success}")
print(f"  Skipped (already exist): {skipped}")
print(f"  Failed:                  {failed}")
print(f"  Total in folder:         {success + skipped}")