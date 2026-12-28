"""One-shot, read-only Telegram delivery test. Never emits an entry or writes state."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from html import escape
import math
import os
import time
import requests
from config import PUBLIC_SPOT_API_URL
from ml_ranker import MLMetaRanker
from production_policy import select_model

def closed_candle(tf, interval_ms):
    response = requests.get(PUBLIC_SPOT_API_URL + "/api/v3/klines",
                            params={"symbol": "BTCUSDT", "interval": tf, "limit": 4},
                            timeout=12)
    response.raise_for_status()
    now_ms = time.time_ns() // 1_000_000
    target = now_ms // interval_ms * interval_ms - 1
    bars = [r for r in response.json() if int(r[6]) <= now_ms]
    if not bars or int(bars[-1][6]) != target:
        raise RuntimeError(f"{tf}: latest closed candle unavailable")
    bar = bars[-1]
    price = float(bar[4])
    if not math.isfinite(price) or price <= 0:
        raise RuntimeError(f"{tf}: invalid close")
    return price, datetime.fromtimestamp((int(bar[6]) + 1) / 1000, timezone.utc)

def main():
    t0 = time.monotonic()
    model = select_model(MLMetaRanker.load())
    if not model.loaded or not model.is_regression or model.metadata.get("ml_enabled") is False:
        raise RuntimeError("Calling model unavailable")
    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(closed_candle, "1h", 3_600_000)
        four = pool.submit(closed_candle, "4h", 14_400_000)
        results = [("1H", one.result()), ("4H", four.result())]
    ist = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(ist)
    lines = ["<b>✓ Scanner · Live connectivity check</b>",
             f"BTCUSDT · {now:%d %b %Y · %H:%M:%S IST}",
             ""]
    for tf, (price, stamp) in results:
        lines.append(f"<b>{tf}</b>  <code>${price:,.2f}</code> · {stamp.astimezone(ist):%H:%M} close")
    version = escape(str(model.metadata.get("model_version") or "unknown"))
    label = escape(model.active_components_label())
    lines.extend(["", f"<b>ML</b> {label} · <code>{version}</code>",
                  f"Market data check <code>{time.monotonic()-t0:.2f}s</code>",
                  "Delivery test · no trade signal"])
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        raise RuntimeError("Telegram credentials not configured")
    # Never log the request URL, which contains the token.
    try:
        response = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                                 json={"chat_id": chat, "text": "\n".join(lines),
                                       "parse_mode": "HTML", "disable_web_page_preview": True},
                                 timeout=12)
    except requests.RequestException:
        raise RuntimeError("Telegram delivery transport failure") from None
    if response.status_code != 200 or response.json().get("ok") is not True:
        raise RuntimeError(f"Telegram delivery failed: HTTP {response.status_code}")
    print("Telegram accepted the live connectivity check; message_id=" +
          str(response.json()["result"]["message_id"]))

if __name__ == "__main__":
    main()
