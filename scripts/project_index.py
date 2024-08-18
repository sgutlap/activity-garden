from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    projects = sorted((root / "projects").glob("*/README.md"))

    print("Project Index")
    print("=" * 40)
    for readme in projects:
        project = readme.parent.name
        print(f"- {project}")


if __name__ == "__main__":
    main()
