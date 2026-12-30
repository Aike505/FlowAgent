"""Acquire pinned official data and evaluator files without converting them."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile
import zlib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("experiments/benchmarks/data")
TABLEBENCH_DATASET = "Multilingual-Multimodal-NLP/TableBench"
TABLEBENCH_REVISION = "2be591af7f378744d375a208b5ac08bfba42f274"
PARROT_DATASET = "momo006/PARROT"
PARROT_REVISION = "965d4d297c2164a612edc028ae314f4c230bb31a"
PARROT_SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Source:
    url: str
    location: str
    commit: str | None = None
    paths: tuple[str, ...] = ()
    required: tuple[str, ...] = ()
    size: int | None = None
    sha256: str | None = None
    git_blob: str | None = None


@dataclass(frozen=True)
class Dataset:
    source: Source
    evaluator_dir: str
    evaluator_source: Source | None = None
    assets: tuple[Source, ...] = ()


def _parrot_asset(path: str, size: int, *, sha256: str | None = None, git_blob: str | None = None) -> Source:
    return Source(f"https://huggingface.co/datasets/{PARROT_DATASET}/resolve/{PARROT_REVISION}/{path}",
                  f"parrot/{path}", size=size, sha256=sha256, git_blob=git_blob)


PARROT_ASSETS = (
    _parrot_asset("README.md", 2980, git_blob="ef3399a24e2a529e00745fd0f0840ca6da40502c"),
    _parrot_asset("test/benchmark.jsonl", 2927758, git_blob="84b6b8bb50f63cb1a9d1e5d332867f3d9b725311"),
    _parrot_asset("test/csv_files.zip", 182719447, sha256="131584a767bbbdd2a52b2fd7332b7e2c8226d2a9c8439c6f50622e364a40f951"),
    _parrot_asset("dev/benchmark.jsonl", 2942860, git_blob="0458283ec8fd63d05d1a79586d96430c282d0dab"),
    _parrot_asset("dev/csv_files.zip", 73943581, sha256="d829fa1832807a98d202beab09f9bcf9d85a0517ce11d8f534a2de1085c66427"),
    _parrot_asset("train/benchmark.jsonl", 30514102, sha256="7534a7d4f0d032bf16de18b7bda458dd11e44584948a8d329eefeea81e95f47c"),
    _parrot_asset("train/csv_files.zip", 693042243, sha256="7126d7ee9b2a5be0f286f970880c5a23bfc76b601b081169c8579621a939a563"),
)


DATASETS = {
    "infiagent": Dataset(
        source=Source(
            url="https://github.com/InfiAgent/InfiAgent.git",
            location="infiagent/repo",
            commit="3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c",
            paths=("examples/DA-Agent/data", "examples/DA-Agent/utils",
                   "examples/DA-Agent/eval_closed_form.py", "examples/DA-Agent/README.md",
                   "examples/DA-Agent/README_eval.md", "README.md", "LICENSE"),
            required=("examples/DA-Agent/data/da-dev-questions.jsonl",
                      "examples/DA-Agent/data/da-dev-labels.jsonl",
                      "examples/DA-Agent/data/da-dev-tables", "examples/DA-Agent/eval_closed_form.py"),
        ),
        evaluator_dir="infiagent/repo/examples/DA-Agent",
    ),
    "prepbench": Dataset(
        source=Source(
            url="https://github.com/TsinghuaDatabaseGroup/prepbench.git",
            location="prepbench/repo",
            commit="993a3139da932e144d588f7b775d092827fc89c8",
            paths=("data", "src", "scripts", "reference/solutions", "docs", "README.md", "LICENSE", "NOTICE.md",
                   "pyproject.toml", "requirements.txt", ".env.example"),
            required=("data", "src/evaluate/gt", "src/evaluate/evaluator.py"),
        ),
        evaluator_dir="prepbench/repo/src/evaluate",
    ),
    "tablebench": Dataset(
        source=Source(
            url=f"https://huggingface.co/datasets/{TABLEBENCH_DATASET}/resolve/{TABLEBENCH_REVISION}/TableBench.jsonl",
            location="tablebench/TableBench.jsonl",
            size=1425254,
            sha256="ebcc6fcea565c9c0a51ecf1c72be58b3b7db7e9466a6a9581d0dc882cc72279e",
        ),
        evaluator_dir="tablebench/evaluator",
        evaluator_source=Source(
            url="https://github.com/TableBench/TableBench.git",
            location="tablebench/evaluator",
            commit="49f399e12bd1487e5b404027c79abefdba370555",
            paths=("metrics", "utils", "eval_tablebench_script.py", "README.md"),
            required=("metrics/qa_metrics.py", "eval_tablebench_script.py"),
        ),
    ),
    "parrot": Dataset(
        source=Source(
            url="https://github.com/A11en0/Text-to-Pipeline.git", location="parrot/repo",
            commit="faaaa73c5247d24f64c93121ab2a32634bcb4f9d",
            paths=("src", "config", "datas", "README.md", "LICENSE", "requirements.txt", "environment.yml"),
            required=("src/agents/executor.py", "src/pipeline/operations.py", "datas/data.py", "LICENSE"),
        ),
        evaluator_dir="parrot/repo",
        assets=PARROT_ASSETS,
    ),
    "statqa": Dataset(
        source=Source(
            url="https://github.com/HKUSTDial/StatQA.git", location="statqa/repo",
            commit="3d5f6b5b6926600dc952f39d79dfdef82999aeeb",
            paths=("StatQA", "Data", "Evaluation", "Script", "Model Answer/Task Performance", "Construction",
                   "README.md", "LICENSE", "requirements.txt", "prompt_wording.py",
                   "analyze_model_answer.py", "path.py", "mappings.py", "utils.py"),
            required=("StatQA/StatQA.json", "StatQA/StatQA.csv", "StatQA/mini-StatQA.json", "StatQA/mini-StatQA.csv",
                      "analyze_model_answer.py", "path.py", "mappings.py", "utils.py", "prompt_wording.py", "LICENSE"),
        ),
        evaluator_dir="statqa/repo",
    ),
}


def _normalized_remote(value: str) -> str:
    value = value.strip().rstrip("/")
    if value.endswith(".git"):
        value = value[:-4]
    return value.lower()


def _long_path(path: Path) -> Path:
    if os.name != "nt" or str(path).startswith("\\\\?\\"):
        return path
    absolute = str(path.absolute())
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def sparse_clone_pinned(
    *,
    source: Source,
    target: Path,
) -> None:
    """Create a pinned partial clone with a deliberately small working tree.

    The Git object database and origin remote are retained for provenance and
    later `git fetch`, while sparse-checkout limits the materialized files to
    benchmark data/evaluation resources.
    """
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git", "clone", "-c", "core.longpaths=true",
            "--filter=blob:none",
            "--no-checkout",
            source.url,
            str(target),
        ],
        check=True,
    )
    _set_sparse_paths(target, source)
    subprocess.run(
        ["git", "-C", str(target), "checkout", "--detach", source.commit],
        check=True,
    )
    validate_pinned_checkout(target, source)


def _set_sparse_paths(target: Path, source: Source) -> None:
    # An anchored pattern matches a file or a whole directory, including LICENSE.
    subprocess.run(["git", "-c", "core.longpaths=true", "-C", str(target), "sparse-checkout", "set", "--no-cone", "--stdin"],
                   input="".join(f"/{path}\n" for path in source.paths), text=True, check=True)


def validate_pinned_checkout(target: Path, source: Source) -> None:
    target = target.resolve()
    if not (target / ".git").exists():
        raise FileNotFoundError(f"Expected a Git checkout at: {target}")

    actual_commit = subprocess.check_output(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual_commit != source.commit:
        raise RuntimeError(
            f"Pinned checkout mismatch at {target}: expected {source.commit}, got {actual_commit}"
        )

    origin = subprocess.check_output(
        ["git", "-C", str(target), "remote", "get-url", "origin"],
        text=True,
    ).strip()
    if _normalized_remote(origin) != _normalized_remote(source.url):
        raise RuntimeError(
            f"Unexpected Git origin at {target}: expected {source.url}, got {origin}"
        )


def _acquire_checkout(source: Source, target: Path, local: Path | None) -> None:
    if target.exists():
        if (target / ".git").exists():
            validate_pinned_checkout(target, source)
            if _missing_tracked_files(target, source):
                _set_sparse_paths(target, source)
                subprocess.run(["git", "-c", "core.longpaths=true", "-C", str(target), "sparse-checkout", "reapply"],
                               check=True)
            _verify_checkout(target, source)
        _check_required_files(target, source)
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="download-", dir=_long_path(target.parent)) as directory:
        checkout = target.parent / Path(directory).name / "repo"
        if local is None:
            sparse_clone_pinned(source=source, target=checkout)
            _verify_checkout(checkout, source)
        else:
            for item in source.paths:
                src, dst = _long_path(local) / item, _long_path(checkout) / item
                if src.is_dir():
                    shutil.copytree(src, dst)
                elif src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        _check_required_files(checkout, source)
        try:
            checkout.replace(target)
        except PermissionError:
            if os.name != "nt" or target.exists():
                raise
            # Windows may refuse to rename a populated checkout with long descendants.
            target.mkdir()
            try:
                shutil.copytree(_long_path(checkout), _long_path(target), dirs_exist_ok=True)
            except Exception:
                if target.resolve().parent == target.parent.resolve():
                    shutil.rmtree(_long_path(target))
                raise


def _check_required_files(target: Path, source: Source) -> None:
    for item in source.required:
        if not (target / item).exists():
            raise FileNotFoundError(f"Missing official source file: {target / item}")


def _missing_tracked_files(target: Path, source: Source) -> list[str]:
    tracked = subprocess.check_output(["git", "-C", str(target), "ls-tree", "-r", "--name-only", "-z",
                                       "HEAD", "--", *source.paths]).decode("utf-8")
    return [item for item in tracked.split("\0") if item and not (_long_path(target) / item).is_file()]


def _verify_checkout(target: Path, source: Source) -> None:
    _check_required_files(target, source)
    missing = _missing_tracked_files(target, source)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} tracked files at {target}: {missing[:5]}")
    changed = subprocess.check_output(["git", "-c", "core.longpaths=true", "-C", str(target), "diff", "--name-only",
                                       "HEAD", "--", *source.paths], text=True).strip()
    if changed:
        raise ValueError(f"Modified official files at {target}: {changed}")


def _verify_file(source: Source, path: Path) -> None:
    size = path.stat().st_size
    if source.size is not None and size != source.size:
        raise ValueError(f"Incorrect file size for {path}: expected {source.size}, got {size}")
    expected = source.sha256 or source.git_blob
    if expected:
        digest = hashlib.sha256() if source.sha256 else hashlib.sha1(f"blob {size}\0".encode("ascii"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def _acquire_file(source: Source, target: Path, local: Path | None) -> None:
    if target.is_file():
        if local is None:
            _verify_file(source, target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if local is not None:
        shutil.copy2(local / target.name if local.is_dir() else local, target)
        return

    print(f"Downloading {source.location}", flush=True)
    with NamedTemporaryFile(prefix=target.name + ".", suffix=".part", dir=target.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with urlopen(source.url, timeout=90) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        _verify_file(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _parrot_references(split_dir: Path) -> dict[str, str]:
    roles: dict[str, str] = {}
    with (split_dir / "benchmark.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for role, names in (("inputs", row["input_table"]), ("targets", [row["target_table"]])):
                for name in names:
                    if Path(name).name != name or "/" in name or "\\" in name or not name.endswith(".csv"):
                        raise ValueError(f"Invalid PARROT table name: {name!r}")
                    if roles.setdefault(name, role) != role:
                        raise ValueError(f"PARROT table is listed as both input and target: {name}")
    if not roles:
        raise ValueError(f"No PARROT tables declared in {split_dir}")
    return roles


def _verify_parrot_table(path: Path, size: int, crc: int) -> None:
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or truncated extracted PARROT table: {path}")
    actual = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            actual = zlib.crc32(chunk, actual)
    if actual != crc:
        raise ValueError(f"Corrupt extracted PARROT table: {path}")


def _parrot_tables(split_dir: Path, *, verify_only: bool) -> None:
    roles = _parrot_references(split_dir)
    with ZipFile(split_dir / "csv_files.zip") as archive:
        members = {}
        for member in archive.infolist():
            name = member.filename.rsplit("/", 1)[-1]
            if not member.is_dir() and name in roles:
                if name in members:
                    raise ValueError(f"Duplicate PARROT archive member: {name}")
                members[name] = member
        missing = set(roles) - members.keys()
        if missing:
            raise FileNotFoundError(f"PARROT archive is missing {len(missing)} referenced tables: {sorted(missing)[:5]}")
        for name, role in roles.items():
            target = split_dir / role / name
            member = members[name]
            if verify_only:
                _verify_parrot_table(target, member.file_size, member.CRC)
                continue
            if target.is_file() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(exist_ok=True)
            with NamedTemporaryFile(suffix=".part", dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                with archive.open(member) as original, temporary.open("wb") as copied:
                    shutil.copyfileobj(original, copied, length=1024 * 1024)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)


def acquire_dataset(
    benchmark: str,
    source_dir: Path | None = None,
    *,
    data_root: Path = PROJECT_ROOT / DATA_ROOT,
) -> Path:
    """Fetch the dataset or copy the declared files from an existing local source."""
    dataset = DATASETS[benchmark]
    source = dataset.source
    target = data_root / source.location
    if source.commit:
        _acquire_checkout(source, target, source_dir)
    else:
        _acquire_file(source, target, source_dir)
    for asset in dataset.assets:
        local_asset = (source_dir.parent / Path(asset.location).relative_to(benchmark)) if source_dir else None
        _acquire_file(asset, data_root / asset.location, local_asset)
    if benchmark == "parrot":
        for split in PARROT_SPLITS:
            _parrot_tables(data_root / benchmark / split, verify_only=False)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), action="append", help="Repeat to select multiple datasets.")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / DATA_ROOT)
    parser.add_argument("--verify-only", action="store_true", help="Check the local snapshot without writing or downloading.")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    for name in dict.fromkeys(args.dataset or DATASETS):
        dataset = DATASETS[name]
        if args.verify_only:
            source = dataset.source
            target = data_root / source.location
            if source.commit:
                validate_pinned_checkout(target, source)
                _verify_checkout(target, source)
            else:
                _verify_file(source, target)
            for asset in dataset.assets:
                _verify_file(asset, data_root / asset.location)
            if name == "parrot":
                for split in PARROT_SPLITS:
                    _parrot_tables(data_root / name / split, verify_only=True)
        else:
            target = acquire_dataset(name, data_root=data_root)
        print(f"{name}: {target}", flush=True)
        if dataset.evaluator_source:
            target = data_root / dataset.evaluator_source.location
            if not args.verify_only:
                _acquire_checkout(dataset.evaluator_source, target, None)
            validate_pinned_checkout(target, dataset.evaluator_source)
            _verify_checkout(target, dataset.evaluator_source)
            print(f"{name} evaluator: {target}", flush=True)


if __name__ == "__main__":
    main()
