"""Download the tau2-bench data files this project uses.

The tau2 package ships code only. The commit below is the v2.0.0 release that
pyproject.toml pins; change both together.

Run: uv run python scripts/fetch_tau2_data.py
"""

from pathlib import Path
from urllib.request import urlopen

from support_agent.config import get_settings

COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
BASE_URL = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{COMMIT}/data"

FILES = [
    *(
        f"tau2/domains/{domain}/{name}"
        for domain in ("retail", "airline")
        for name in ("db.json", "policy.md", "tasks.json", "split_tasks.json")
    ),
    *(
        f"tau2/domains/telecom/{name}"
        for name in (
            "db.toml",
            "user_db.toml",
            "main_policy.md",
            "tech_support_manual.md",
            "tech_support_workflow.md",
            "tasks.json",
            "split_tasks.json",
        )
    ),
    # tau2's batch runner loads the English language pack for every run.
    "tau2/multilingual/en/pack.yaml",
    *(
        f"tau2/multilingual/en/{domain}_{kind}_en.json"
        for domain in ("retail", "telecom")
        for kind in ("metadata", "tasks")
    ),
    "tau2/multilingual/en/airline_metadata_en.json",
]


def main() -> None:
    data_dir: Path = get_settings().tau2_data_dir
    for name in FILES:
        target = data_dir / name
        if target.exists():
            print(f"have  {name}")
            continue
        with urlopen(f"{BASE_URL}/{name}", timeout=120) as response:
            content = response.read()
        target.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so an interrupted run never leaves a partial file behind.
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(content)
        partial.rename(target)
        print(f"fetched {name} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
