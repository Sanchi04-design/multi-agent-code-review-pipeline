import subprocess


def make_archive(folder: str, dest: str, exclude: list[str] | None = None) -> None:
    """Create a .tar.gz of `folder` at `dest`, leaving out files matching `exclude` globs."""
    args = ["tar", "-czf", dest]
    for pattern in exclude or []:
        args.append(f"--exclude={pattern}")
    args += ["--", folder]
    subprocess.run(args, check=True)
