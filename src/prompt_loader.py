from pathlib import Path
import yaml

PROMPTS_DIR = Path("prompts")


def load_prompt_config(version: str = "v1") -> dict:
    prompt_path = PROMPTS_DIR / f"{version}.yaml"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt config not found: {prompt_path}")

    with prompt_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)