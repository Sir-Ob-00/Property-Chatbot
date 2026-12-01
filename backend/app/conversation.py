"""Listing clarification using caller-held context and authoritative catalogue data."""
import json
import re
from urllib.parse import urlsplit, parse_qsl, urlencode, unquote

from .retrieval import filters_from, retrieve


def encode_state(pending, clues, query):
    # Keep within ChatRequest.previous_query's existing 1200-character limit.
    return "prinbot:" + json.dumps({"pending": pending[:650], "clues": clues,
                                    "query": (query or "")[:180]}, separators=(",", ":"), ensure_ascii=False)


def _url(value):
    parsed = urlsplit(value.rstrip(".,)"))
    return (parsed.scheme.lower(), parsed.netloc.lower(), unquote(parsed.path).rstrip("/"),
            tuple(sorted(parse_qsl(parsed.query))))


def resolve(message, listings, previous_clues, previous_ids, awaiting):
    normalized = message.casefold()
    for word, number in {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                         "six": 6}.items():
        normalized = re.sub(r"\b" + word + r"(?=[ -]bed)", str(number), normalized)
    clues = {k: v for k, v in (previous_clues if isinstance(previous_clues, dict) else {}).items()
             if k in {"location", "property_type", "bedrooms", "max_price", "exclusive_max"}}
    clues.update(filters_from(normalized, listings))
    area = re.search(r"\b(?:in|near|around)\s+([\w -]+?)(?:[?.!,]|$)", normalized)
    if area and not re.match(r"(?:dollars?|usd|ghs)\b", area[1]) and "location" not in filters_from(normalized, listings):
        clues["location"] = area[1].strip().title()[:80]
    urls = re.findall(r"https?://[^\s<>]+", message)
    if urls:
        return [item for item in listings if item.get("status") == "active" and item.get("url")
                and any(_url(url) == _url(item["url"]) for url in urls)], clues
    titles = [item for item in listings if item.get("title") and
              item["title"].casefold() in normalized and item.get("status") == "active"]
    if titles:
        return titles, clues
    if re.fullmatch(r"(?:that|this|it)(?: one)?[.!?]?", normalized) and len(previous_ids) > 1:
        return [item for listing_id in previous_ids for item in listings
                if item["id"] == listing_id and item.get("status") == "active"], clues
    if clues:
        return retrieve(normalized, listings, clues, limit=len(listings)), clues
    if len(previous_ids) == 1 and re.search(r"\b(it|that|this|one|listing|property)\b", normalized):
        return [item for item in listings if item["id"] == previous_ids[0] and item.get("status") == "active"], clues
    return None, clues


def clarification(matches, clues):
    if matches:
        options = "\n".join(f'{i+1}. {item.get("title") or item["id"]} — {item.get("location") or "Location unknown"}: {item.get("url") or "Link unavailable"}'
                            for i, item in enumerate(matches[:3]))
        return "I found a few possibilities:\n" + options + "\nWhich one do you mean?"
    if matches == []:
        if "location" in clues:
            return "I couldn’t find an active listing with those details. Is there another area you’d consider?"
        return "I couldn’t find an active listing with those details. Which area is it in?"
    if "location" in clues:
        return "Thanks. What kind of property is it?"
    return "That’s fine. Can you share the listing link, or tell me where the property is and what kind it is?"
