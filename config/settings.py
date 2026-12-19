"""Central configuration for all detection thresholds and application settings."""
from pydantic import field_validator
from pydantic_settings import BaseSettings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    # Application
    app_name: str = "ClaudeDoc QA Agent"
    app_version: str = "1.0.0"
    debug: bool = False

    # API
    host: str = "127.0.0.1"   # Docker starts uvicorn with its own --host
    port: int = 8000

    # Google Gemini
    google_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker: str = "redis://localhost:6379/0"
    celery_backend: str = "redis://localhost:6379/1"

    # Storage
    upload_dir: Path = Path("uploads")
    report_dir: Path = Path("reports")
    cache_dir: Path = Path("cache")
    max_upload_size_mb: int = 200
    # Limits for crafted or broken files, which could otherwise use up memory or time.
    max_pages: int = 2000                    # pages per PDF
    max_page_pixels: int = 6_000_000         # a rendered page is scaled down to at most this
    max_image_pixels: int = 100_000_000      # uploaded image files

    # Login (backend/app/auth.py). Accounts: python -m app.users add <name>
    # Users and who owns each job. A relative path counts from the repository root, so
    # the API and the account command find the same file wherever they are started.
    user_db_path: Path = ROOT / "users" / "users.db"
    auth_secret_key: str = ""        # signs login tokens; blank = made once, kept next to user_db_path
    token_lifetime_hours: int = 12
    min_password_length: int = 10
    login_max_failures: int = 5      # wrong passwords for one username before a lockout
    login_lockout_minutes: int = 15

    # GPU
    use_gpu: bool = True
    rocm_visible_devices: str = "0"

    # ---- Blank Page Detection ----
    # Tuned on the dev split of the golden set (pipeline/eval_golden_set.py)
    blank_page_min_contrast: int = 15        # a mark differs from the paper by more than this
    blank_page_min_mark_px: int = 10         # smallest mark that counts, on a 1400 px page
    blank_page_dark_cover_level: int = 110   # darker pages are covers, never blank

    # ---- Skew Detection ----
    skew_threshold_degrees: float = 2.0
    skew_max_angle_degrees: float = 20.0     # search range
    skew_min_sharpness: float = 1.8          # how clearly text rows must line up

    # ---- Scanner Artifact Detection ----
    artifact_line_span_ratio: float = 0.80        # must span >80% of dimension
    artifact_intensity_variance_max: float = 10.0  # uniform intensity
    artifact_min_pages_same_position: int = 3      # same pos on N+ pages
    artifact_line_width_min: int = 1
    artifact_line_width_max: int = 3
    artifact_position_tolerance_px: int = 5
    artifact_conditions_required: int = 3

    # ---- Foreign Object Detection ----
    yolo_model_path: str = "yolov8n.pt"
    yolo_confidence_threshold: float = 0.70
    foreign_object_critical_coverage: float = 0.05   # > 5% = critical
    foreign_object_warning_coverage: float = 0.01    # 1-5% = warning
    # Fine-tuned EfficientNetV2-S classifier (pipeline/fo_classifier_effv2s.pt).
    # Trained on scanned books plus illustrated publications, split by BOOK. Printed
    # colour and pictures appear equally in both classes, so they are not flagged by
    # themselves (2026-12-14). The decision threshold (0.70) is stored in the checkpoint.
    enable_foreign_object_classifier: bool = True
    fo_classifier_path: str = ""                     # blank = use pipeline/ checkpoint

    # ---- Folded Page Detection ----
    fold_min_leg_ratio: float = 0.05         # fold size along an edge, fraction of the short side
    fold_max_leg_ratio: float = 0.30
    fold_min_contrast: int = 12              # brightness change across the crease
    fold_min_support: float = 0.96           # fraction of the crease that must be visible

    # ---- Missing Page Detection ----
    page_number_confidence_threshold: float = 0.6

    # ---- Report ----
    thumbnail_width: int = 400
    thumbnail_height: int = 566
    report_dpi: int = 150

    @field_validator("user_db_path")
    @classmethod
    def _from_root(cls, path: Path) -> Path:
        return path if path.is_absolute() else ROOT / path

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"  # .env may hold keys this app does not use


settings = Settings()

# Ensure storage dirs exist
for d in [settings.upload_dir, settings.report_dir, settings.cache_dir]:
    d.mkdir(parents=True, exist_ok=True)
