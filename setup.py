from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="abalytics",
    version="5.0.0",
    author="Janis Berneker",
    packages=find_packages(include=["abalytics", "abalytics.*"]),
    license="LICENSE",
    description="Advanced A/B Testing Statistical Analytics",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    install_requires=[
        "pandas>=2.2.0",
        "scipy>=1.12.0",
        "statsmodels>=0.14.6",
        "scikit-posthocs>=0.12.0",
        "pingouin>=0.5.5",
        "tabulate>=0.9.0",
        "numpy>=1.23.5",
        "pydantic>=2.6,<3",
    ],
    python_requires=">=3.11",
    extras_require={"test": ["pytest>=9.0.3", "pytest-cov>=5"]},
    project_urls={
        "Repository": "https://github.com/BigBerny/abalytics",
    },
)
