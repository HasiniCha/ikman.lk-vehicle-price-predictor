"""
Sri Lanka Vehicle Price Scraper — ikman.lk (v3)
================================================
- Scrapes specific vehicle categories (no parts/accessories)
- Extracts data from window.initialData JSON
- Features: brand, year, condition, transmission, fuel_type, engine_cc, mileage_km, vehicle_type
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re
import json
import logging
from pathlib import Path
from datetime import datetime

TARGET     = 2000
OUTPUT_DIR = Path("./vehicle_dataset_New")
OUTPUT_DIR.mkdir(exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Maps category slug → human-readable vehicle_type label
CATEGORIES = {
    "cars-for-sale"     : "Car",
    "vans"              : "Van",
    "suvs-jeeps"        : "SUV/Jeep",
    "motorcycles"       : "Motorcycle",
    "lorries-trucks"    : "Lorry/Truck",
    "electric-vehicles" : "Electric",
    "three-wheelers"    : "Three-Wheeler",
    "buses-and-coaches" : "Bus",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUT_DIR / "scrape_log_v3.txt", mode="w", encoding="utf-8"),
    ]
)
log = logging.getLogger()


def cat_url(category, page):
    return f"https://ikman.lk/en/ads/sri-lanka/{category}?sort=date&order=desc&page={page}"


def clean_price(text):
    if not text:
        return None
    nums = re.sub(r"[^\d]", "", str(text))
    if nums:
        p = int(nums)
        if 100_000 <= p <= 100_000_000:
            return p
    return None


def extract_json_from_script(text):
    idx = text.find("window.initialData")
    if idx == -1:
        return None
    start = text.find("{", idx)
    if start == -1:
        return None
    depth = 0
    i = start
    in_string = False
    escape_next = False
    while i < len(text):
        c = text[i]
        if escape_next:
            escape_next = False
            i += 1
            continue
        if c == '\\' and in_string:
            escape_next = True
            i += 1
            continue
        if c == '"':
            in_string = not in_string
        if not in_string:
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        return None
        i += 1
    return None


def get_listing_urls(category, page):
    url = cat_url(category, page)
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return []
        soup = BeautifulSoup(r.text, "lxml")
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if re.search(r"/en/ad/[^/]+-\d+", href):
                full = ("https://ikman.lk" + href if href.startswith("/") else href).split("?")[0]
                if full not in links:
                    links.append(full)
        return list(dict.fromkeys(links))
    except Exception as e:
        log.warning(f"  Failed to get URLs: {e}")
        return []


def parse_listing(url, vehicle_type):
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return None
        soup = BeautifulSoup(r.text, "lxml")

        initial_data = None
        for script in soup.find_all("script"):
            text = script.string or ""
            if "window.initialData" in text and "adDetail" in text:
                initial_data = extract_json_from_script(text)
                if initial_data:
                    break

        if not initial_data:
            return None

        try:
            ad = initial_data["adDetail"]["data"]["ad"]
        except (KeyError, TypeError):
            return None

       
        try:
            cat_name = initial_data.get("category", {}).get("name", "")
            if "part" in cat_name.lower() or "accessor" in cat_name.lower():
                return None
        except Exception:
            pass

        try:
            price = clean_price(ad["money"]["amount"])
        except Exception:
            price = None
        if not price:
            return None

        title = ad.get("title", "")

        props = {}
        for p in ad.get("properties", []):
            label = p.get("label", "").lower().strip()
            value = p.get("value", "").strip()
            if label and value:
                props[label] = value

        brand        = props.get("brand", "")
        year_raw     = (props.get("year of manufacture") or props.get("model year") or props.get("year") or "")
        condition    = props.get("condition", "").lower()
        transmission = props.get("transmission", "").lower()
        fuel_type    = props.get("fuel type", "").lower()
        engine_raw   = props.get("engine capacity", "")
        mileage_raw  = props.get("mileage", "")

        year = None
        m = re.search(r"(19|20)\d{2}", str(year_raw))
        if m:
            year = int(m.group())

        cc_match = re.search(r"(\d+)", str(engine_raw))
        engine_cc_val = int(cc_match.group(1)) if cc_match else None

        km_match = re.search(r"(\d[\d,]*)", str(mileage_raw))
        mileage_val = None
        if km_match:
            mileage_val = int(re.sub(r"[^\d]", "", km_match.group(1)))
            if mileage_val > 999_999:
                mileage_val = None

        if not brand:
            known = ["toyota", "honda", "nissan", "suzuki", "mitsubishi", "mazda",
                     "hyundai", "kia", "ford", "bmw", "mercedes", "audi", "perodua",
                     "isuzu", "tata", "bajaj", "tvs", "hero", "yamaha", "volkswagen",
                     "subaru", "lexus", "land rover", "jeep", "daihatsu"]
            tl = title.lower()
            for b in known:
                if b in tl:
                    brand = b.title()
                    break

        try:
            location = ad["location"]["parent"]["name"]
        except Exception:
            try:
                location = ad["location"]["name"]
            except Exception:
                location = ""

        return {
            "title"        : title,
            "vehicle_type" : vehicle_type,
            "brand"        : brand,
            "year"         : year,
            "condition"    : condition,
            "transmission" : transmission,
            "fuel_type"    : fuel_type,
            "engine_cc"    : engine_cc_val,
            "mileage_km"   : mileage_val,
            "district"     : location,
            "price_lkr"    : price,
            "url"          : url,
            "scraped_at"   : datetime.now().isoformat(),
        }

    except Exception as e:
        log.warning(f"Error parsing {url}: {e}")
        return None


def main():
    log.info("=" * 60)
    log.info("  ikman.lk Vehicle Scraper v3")
    log.info(f"  Target: {TARGET} records from {len(CATEGORIES)} categories")
    log.info("=" * 60)

    records = []
    seen_urls = set()
    cat_list = list(CATEGORIES.keys())
    cat_pages = {cat: 1 for cat in cat_list}
    cat_empty = {cat: 0 for cat in cat_list}

    while len(records) < TARGET:
        active_cats = [c for c in cat_list if cat_empty[c] < 3]
        if not active_cats:
            log.info("All categories exhausted.")
            break

        for cat in active_cats:
            if len(records) >= TARGET:
                break

            vehicle_type = CATEGORIES[cat]
            page = cat_pages[cat]
            urls = get_listing_urls(cat, page)

            if not urls:
                cat_empty[cat] += 1
                cat_pages[cat] += 1
                continue

            cat_empty[cat] = 0
            new_urls = [u for u in urls if u not in seen_urls]
            seen_urls.update(new_urls)
            log.info(f"[{cat} / {vehicle_type}] p{page} → {len(new_urls)} new | total: {len(records)}")

            for url in new_urls:
                if len(records) >= TARGET:
                    break
                record = parse_listing(url, vehicle_type)
                if record:
                    records.append(record)
                    if len(records) % 100 == 0:
                        log.info(f"  ✓ {len(records)} records")
                time.sleep(0.7)

            cat_pages[cat] += 1
            time.sleep(1.0)

    if not records:
        log.warning("No records collected!")
        return

    df = pd.DataFrame(records)
    df = df.dropna(subset=["price_lkr", "brand", "year"])
    df = df[df["price_lkr"].between(100_000, 100_000_000)]
    df = df[df["year"].between(1980, 2026)]

    for col in ["condition", "transmission", "fuel_type"]:
        df[col] = df[col].str.lower().str.strip()
        df[col] = df[col].replace("", "unknown").fillna("unknown")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"vehicles_v3_{ts}.csv"
    df.to_csv(path, index=False)

    log.info("=" * 60)
    log.info(f"SAVED {len(df)} records → {path}")
    log.info("Vehicle type breakdown:")
    log.info(f"\n{df['vehicle_type'].value_counts().to_string()}")
    log.info("\nFeature coverage:")
    for col in ["brand", "year", "condition", "transmission", "fuel_type", "engine_cc", "mileage_km"]:
        filled = df[col].notna().sum()
        pct = 100 * filled / len(df)
        log.info(f"  {col:15s}: {filled:4d}/{len(df)} ({pct:.0f}%)")
    log.info(f"Top brands: {df['brand'].value_counts().head(8).to_dict()}")
    log.info(f"Fuel types: {df['fuel_type'].value_counts().to_dict()}")
    log.info(f"Conditions: {df['condition'].value_counts().to_dict()}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()