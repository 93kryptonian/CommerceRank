"""Typed project configuration loaded from configs/*.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


class Paths(BaseModel):
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    features_dir: Path
    artifacts_dir: Path
    reports_dir: Path

    def resolve(self, root: Path) -> Paths:
        return Paths(**{k: (root / v) for k, v in self.model_dump().items()})


class DuckDBSettings(BaseModel):
    memory_limit: str = "10GB"
    threads: int = 8
    temp_directory: Path = Path("data/interim/duckdb_tmp")


class RawFiles(BaseModel):
    transactions: str
    customers: str
    articles: str


class InterimSettings(BaseModel):
    transactions_dir: str
    customers_file: str
    articles_file: str


class ProcessedSettings(BaseModel):
    transactions_dir: str
    interactions_dir: str
    customers_file: str
    articles_file: str


class ParquetSettings(BaseModel):
    compression: str = "zstd"
    row_group_size: int = 1_000_000


class PreprocessingSettings(BaseModel):
    postal_placeholder_min_share: float = 0.01
    price_outlier_low: float = 0.1
    price_outlier_high: float = 10.0
    quantity_weight_cap: int = 10


class Settings(BaseModel):
    project: str
    seed: int
    paths: Paths
    duckdb: DuckDBSettings
    raw_files: RawFiles
    interim: InterimSettings
    processed: ProcessedSettings
    parquet: ParquetSettings = ParquetSettings()
    preprocessing: PreprocessingSettings = PreprocessingSettings()

    # Convenience accessors -------------------------------------------------
    def raw_path(self, name: str) -> Path:
        return self.paths.raw_dir / getattr(self.raw_files, name)

    # interim: typed 1:1 copy of raw
    @property
    def interim_transactions_dir(self) -> Path:
        return self.paths.interim_dir / self.interim.transactions_dir

    @property
    def interim_customers(self) -> Path:
        return self.paths.interim_dir / self.interim.customers_file

    @property
    def interim_articles(self) -> Path:
        return self.paths.interim_dir / self.interim.articles_file

    # processed: cleaned, integer-keyed
    @property
    def processed_transactions_dir(self) -> Path:
        return self.paths.processed_dir / self.processed.transactions_dir

    @property
    def processed_interactions_dir(self) -> Path:
        return self.paths.processed_dir / self.processed.interactions_dir

    @property
    def processed_customers(self) -> Path:
        return self.paths.processed_dir / self.processed.customers_file

    @property
    def processed_articles(self) -> Path:
        return self.paths.processed_dir / self.processed.articles_file


def _read_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def load_settings(config_dir: Path = CONFIG_DIR, root: Path = PROJECT_ROOT) -> Settings:
    merged: dict = {}
    for name in ("base.yaml", "data.yaml"):
        merged.update(_read_yaml(config_dir / name))
    settings = Settings(**merged)
    settings.paths = settings.paths.resolve(root)
    settings.duckdb.temp_directory = root / settings.duckdb.temp_directory
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
