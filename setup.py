"""Bundle registered programs, configuration and score tables in installed wheels."""
from pathlib import Path
from shutil import copyfile

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class BuildPy(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "cellaudit" / "resources"
        for line in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
            # Only the explicit resource list is public. Local endpoint files,
            # caches and arbitrary user programs must stay out of the wheel.
            if not line.startswith("include "):
                continue
            relative = Path(line.removeprefix("include "))
            if relative.parts[0] not in {"assets", "configs", "programs", "revision"}:
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(ROOT / relative, destination)


setup(cmdclass={"build_py": BuildPy})
