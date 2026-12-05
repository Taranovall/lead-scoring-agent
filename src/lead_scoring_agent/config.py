from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ScoringConfig:
    categories: dict[str, str]  # name -> description
    scoring: dict[int, str]  # score -> criteria

    @property
    def category_names(self) -> list[str]:
        return list(self.categories)

    def as_prompt(self) -> str:
        cats = "\n".join(f"- {name}: {desc}" for name, desc in self.categories.items())
        scores = "\n".join(f"- {score}: {desc}" for score, desc in sorted(self.scoring.items()))
        return f"Allowed categories:\n{cats}\n\nScoring criteria:\n{scores}"


def load_config(path: str | Path) -> ScoringConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    categories = {c["name"]: c["description"] for c in raw["categories"]}
    scoring = {int(k): v for k, v in raw["scoring"].items()}
    return ScoringConfig(categories=categories, scoring=scoring)
