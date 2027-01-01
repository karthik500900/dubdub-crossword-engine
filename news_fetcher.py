import os
import json
import time
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = Path("data")
CACHE_DIR.mkdir(exist_ok=True)

TOPIC_QUERIES = {
    "sports": "cricket OR football OR tennis OR championship OR tournament OR olympics",
    "entertainment": "movie OR film OR album OR singer OR actor OR box office OR concert",
    "current_affairs": "economy OR government OR technology OR merger OR parliament OR summit",
}

def fetch_news_for_date(news_date: str, per_topic: int = 12) -> list[dict]:
    """Fetch and cache articles strictly published on `news_date` (YYYY-MM-DD)."""
    cache_file = CACHE_DIR / f"news_{news_date}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    newsapi_key = os.getenv("NEWSAPI_KEY", "").strip()
    gnews_key = os.getenv("GNEWS_API_KEY", "").strip()

    if not newsapi_key and not gnews_key:
        raise RuntimeError("Set NEWSAPI_KEY or GNEWS_API_KEY in your .env file.")

    articles = []
    seen_urls = set()

    for topic, query in TOPIC_QUERIES.items():
        fetched = (
            _fetch_newsapi(newsapi_key, query, news_date, per_topic)
            if newsapi_key
            else _fetch_gnews(gnews_key, query, news_date, per_topic)
        )
        for item in fetched:
            url = item.get("url", "").strip()
            title = (item.get("title") or "").strip()
            if not url.startswith("http") or not title or url in seen_urls:
                continue
            seen_urls.add(url)
            articles.append(
                {
                    "topic": topic,
                    "title": title,
                    "description": (item.get("description") or "").strip(),
                    "content": (item.get("content") or item.get("description") or title).strip(),
                    "url": url,
                    "published_date": news_date,
                }
            )
        time.sleep(0.35)

    if len(articles) < 12:
        raise RuntimeError(
            f"Only found {len(articles)} articles for {news_date}. "
            "Pick a recent date within your API plan's window."
        )

    cache_file.write_text(json.dumps(articles, indent=2), encoding="utf-8")
    return articles

def _fetch_newsapi(api_key: str, query: str, news_date: str, page_size: int) -> list[dict]:
    endpoint = "https://newsapi.org" + "/v2/everything"
    resp = requests.get(
        endpoint,
        params={
            "q": query,
            "from": f"{news_date}T00:00:00",
            "to": f"{news_date}T23:59:59",
            "language": "en",
            "sortBy": "relevancy",
            "pageSize": page_size,
            "apiKey": api_key,
        },
        timeout=20,
    )
    if not resp.text.strip():
        raise RuntimeError(f"NewsAPI returned an empty response (HTTP {resp.status_code}).")
    data = resp.json()
    if data.get("status") != "ok":
        raise RuntimeError(f"NewsAPI error ({data.get('code')}): {data.get('message')}")
    return data.get("articles", [])

def _fetch_gnews(api_key: str, query: str, news_date: str, max_items: int) -> list[dict]:
    endpoint = "https://gnews.io" + "/api/v4/search"
    resp = requests.get(
        endpoint,
        params={
            "q": query,
            "from": f"{news_date}T00:00:00Z",
            "to": f"{news_date}T23:59:59Z",
            "lang": "en",
            "max": min(max_items, 10),
            "apikey": api_key,
        },
        timeout=20,
    )
    if not resp.text.strip():
        raise RuntimeError(f"GNews returned an empty response (HTTP {resp.status_code}).")
    data = resp.json()
    if "errors" in data:
        raise RuntimeError(f"GNews error: {data['errors']}")
    return data.get("articles", [])
