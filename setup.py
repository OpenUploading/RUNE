"""Install the archived result files next to the package."""
import json
from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
SUMMARY = "experiments/report_20261113/corpus-means.json"
HEAD = "experiments/joint_versions/primary/e3/joint_all/head-1e-06.npz"


class BuildWithEvidence(build_py):
    def run(self):
        super().run()
        summary = json.loads((ROOT / SUMMARY).read_text(encoding="utf-8"))
        for relative in [*summary["source_sha256"], SUMMARY, HEAD]:
            destination = Path(self.build_lib) / "meg2text" / "_data" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(ROOT / relative, destination)


setup(cmdclass={"build_py": BuildWithEvidence})
