"""Allow only the manual marola-gpt job on piabrota3, then run the devkit guard."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

WORKFLOWS = Path(".github/workflows")
PUBLISH = "marola-gpt-publish.yml"


def main() -> int:
    with (WORKFLOWS / PUBLISH).open(encoding="utf-8") as stream:
        workflow = yaml.load(stream, Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    if set(workflow["on"]) != {"workflow_dispatch"} or set(jobs) != {"publish"}:
        raise SystemExit("marola-gpt publish must have one job and a manual trigger")
    job = jobs["publish"]
    expected_runner = {
        "group": "marola-gpt",
        "labels": ["self-hosted", "linux", "x64", "piabrota3"],
    }
    if job["runs-on"] != expected_runner:
        raise SystemExit("marola-gpt publish must target piabrota3")
    if job["if"] != "github.ref == 'refs/heads/main'":
        raise SystemExit("marola-gpt publish must require main")

    with tempfile.TemporaryDirectory() as directory:
        for path in WORKFLOWS.iterdir():
            if path.is_file() and path.name != PUBLISH:
                shutil.copyfile(path, Path(directory) / path.name)
        return subprocess.run([*sys.argv[1:], directory], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
