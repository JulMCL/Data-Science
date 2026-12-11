from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENRE_ALIASES_PATH = PROJECT_ROOT / "config" / "genre_aliases.json"

REQUIRED_SCHEMA_KEYS = ("columns", "primary_key", "column_roles", "model_task")

# Known bounds and allowed values
ALLOWED_TERRITORIES = {"US", "GB", "ES", "MT"}
ALLOWED_SERVICES = {"StreamWave", "VistaPlay"}

RANGE_BOUNDS = {
    "spotlight_week": (0, 1),
    "marketing_index": (0.0, 100.0),
    "user_rating": (0.0, 10.0),
    "completion_rate": (0.0, 1.0),
    "watch_hours": (0.0, float("inf")),
    "active_accounts": (0, float("inf")),
    "season_number": (0, float("inf")),
    "social_mentions": (0, float("inf")),
    "next_week_watch_hours": (0.0, float("inf"))
}

NON_NEGATIVE_COLUMNS = [
    "active_accounts",
    "season_number",
    "spotlight_week",
    "marketing_index",
    "social_mentions",
    "user_rating",
    "completion_rate",
    "watch_hours",
    "next_week_watch_hours",
    "following_week_buzz"
]

CATEGORY_COLUMNS = {
    "primary_genre": None,
    "territory": ALLOWED_TERRITORIES,
    "service": ALLOWED_SERVICES,
}

DATE_FORMAT = "%Y-%m-%d"