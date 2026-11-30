import json
import logging
import math
import os
from decimal import Decimal
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

DEFAULT_EXCHANGE_RATE_URL = (
    "https://prince-b-wcm-backend.onrender.com/api/v1/exchange-rates/ghs-usd"
)
EXCHANGE_RATE_TIMEOUT_SECONDS = 8


class ExchangeRateUnavailable(Exception):
    pass


def load_exchange_rate():
    url = os.getenv("EXCHANGE_RATE_URL", DEFAULT_EXCHANGE_RATE_URL).strip()
    try:
        if urlparse(url).scheme != "https" or not urlparse(url).netloc:
            raise ValueError("Configure an HTTPS EXCHANGE_RATE_URL")
        request = Request(url, headers={"Accept": "application/json"})
        with urlopen(request, timeout=EXCHANGE_RATE_TIMEOUT_SECONDS) as response:
            if getattr(response, "status", 200) != 200:
                raise ValueError("Exchange-rate endpoint returned an unsuccessful status")
            if urlparse(response.url).scheme != "https":
                raise ValueError("Exchange-rate endpoint redirected away from HTTPS")
            raw = response.read(65_537)
        if len(raw) > 65_536:
            raise ValueError("Exchange-rate response too large")
        payload = json.loads(raw.decode("utf-8-sig"))
        if (
            not isinstance(payload, dict)
            or payload.get("base") != "GHS"
            or payload.get("quote") != "USD"
        ):
            raise ValueError("Unexpected exchange-rate response")
        rate = payload.get("rate")
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid USD-per-GHS rate")
        stale = payload.get("stale", False)
        if type(stale) is not bool:
            raise ValueError("Invalid exchange-rate freshness")
        as_of = payload.get("asOf") or payload.get("fetchedAt")
        return {
            "rate": Decimal(str(rate)),
            "stale": stale,
            "as_of": as_of if isinstance(as_of, str) else None,
        }
    except (OSError, TimeoutError, TypeError, ValueError, UnicodeDecodeError, URLError) as error:
        logger.warning("Exchange rate unavailable: %s", type(error).__name__)
        raise ExchangeRateUnavailable(
            "The GHS-to-USD exchange rate is temporarily unavailable."
        ) from error
