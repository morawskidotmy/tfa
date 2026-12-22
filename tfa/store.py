"""Local model store — manifests, weights and Modelfiles under ``~/.tfa``."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import uuid
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .jsonutil import dumps as json_dumps
from .models import build_engine

_REF_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*(?::[a-z0-9._-]+)?$", re.IGNORECASE)


class StoreError(RuntimeError):
    pass


class ModelNotFound(StoreError):
    pass


class ModelExists(StoreError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


def _validate_manifest_fields(manifest: dict[str, Any], ref: str) -> None:
    if "name" in manifest and (
        not isinstance(manifest["name"], str) or not manifest["name"].strip()
    ):
        raise StoreError(f"corrupt manifest for {ref}: invalid name")
    if "name" in manifest and manifest["name"].lower() != ref.lower():
        raise StoreError(
            f"corrupt manifest for {ref}: name {manifest['name']!r} does not match path"
        )
    for key in ("params", "state", "data", "metrics"):
        if key in manifest and manifest[key] is not None and not isinstance(manifest[key], dict):
            raise StoreError(f"corrupt manifest for {ref}: {key} must be an object")
    for key in ("engine", "catalog", "state_file", "state_rev"):
        if key in manifest and manifest[key] is not None and not isinstance(manifest[key], str):
            raise StoreError(f"corrupt manifest for {ref}: {key} must be a string")
    data = manifest.get("data")
    if isinstance(data, dict):
        for key in ("source", "target", "time_column", "freq", "fill"):
            if key in data and data[key] is not None and not isinstance(data[key], str):
                raise StoreError(f"corrupt manifest for {ref}: data.{key} must be a string")
        options = data.get("market_options")
        if options is not None and not isinstance(options, dict):
            raise StoreError(f"corrupt manifest for {ref}: data.market_options must be an object")
    for key in ("target", "freq", "fill"):
        if key in manifest and manifest[key] is not None and not isinstance(manifest[key], str):
            raise StoreError(f"corrupt manifest for {ref}: {key} must be a string")


def split_ref(ref: str) -> tuple[str, str]:
    ref = str(ref).strip()
    if not ref:
        raise StoreError("model name cannot be empty")
    name, sep, tag = ref.rpartition(":")
    if not sep or "/" in tag or not tag:
        return ref, "latest"
    return name, tag


def normalize_ref(ref: str) -> str:
    name, tag = split_ref(ref)
    name = name.strip().strip("/")
    if not name:
        raise StoreError("model name cannot be empty")
    parts = Path(name).parts
    if any(part in {".", ".."} or part.startswith(".") for part in parts):
        raise StoreError(f"invalid model name {ref!r}")
    if not _REF_RE.match(name):
        raise StoreError(
            f"invalid model name {ref!r}; use letters, digits, '.', '_', '-' and optional ':tag'"
        )
    if (
        not re.fullmatch(r"[a-z0-9._-]+", tag, re.IGNORECASE)
        or tag in {".", ".."}
        or tag.startswith(".")
    ):
        raise StoreError(f"invalid tag in {ref!r}")
    return f"{name}:{tag}"


def _display_name(ref: str) -> str:
    return ref


class ModelStore:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root is not None else config.models_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self._mutex = threading.RLock()

    # -- paths -------------------------------------------------------------
    def path_for(self, ref: str) -> Path:
        name, tag = split_ref(normalize_ref(ref))
        path = (self.root / name / tag).resolve()
        root = self.root.resolve()
        if path == root or path.parent == root or root not in path.parents:
            raise StoreError(f"model path escapes the store: {ref!r}")
        return path

    def exists(self, ref: str) -> bool:
        try:
            return (self.path_for(ref) / "manifest.json").is_file()
        except StoreError:
            return False

    def find(self, ref: str) -> str | None:
        """Resolve a case-insensitive reference to a canonical ``name:tag``."""
        try:
            canonical = normalize_ref(ref)
        except StoreError:
            return None
        if self.exists(canonical):
            try:
                self.read_manifest(canonical)
            except StoreError:
                return None
            return canonical
        name, tag = split_ref(canonical)
        for manifest in self.list():
            if manifest.get("name", "").lower() == canonical.lower():
                return manifest["name"]
        for manifest in self.list():
            m_name, m_tag = split_ref(manifest.get("name", ""))
            if m_name.lower() == name.lower() and m_tag.lower() == tag.lower():
                return manifest["name"]
        return None

    def find_corrupt(self, ref: str) -> str | None:
        """Find an existing model whose manifest fails validation."""
        try:
            canonical = normalize_ref(ref)
            target_name, target_tag = split_ref(canonical)
        except StoreError:
            canonical = None
            target_name = target_tag = None
        ref_text = str(ref).strip().lower()
        root = self.root.resolve()
        for path in self.root.rglob("manifest.json"):
            try:
                relative = path.parent.resolve().relative_to(root)
            except ValueError:
                continue
            if len(relative.parts) < 2 or any(part.startswith(".") for part in relative.parts):
                continue
            name = "/".join(relative.parts[:-1])
            tag = relative.parts[-1]
            candidate = f"{name}:{tag}"
            try:
                self.read_manifest(candidate)
                continue
            except StoreError:
                pass
            if (
                target_name is not None
                and name.lower() == target_name.lower()
                and tag.lower() == target_tag.lower()
            ):
                return candidate
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError, RecursionError):
                raw = None
            if isinstance(raw, dict):
                raw_name = raw.get("name")
                display = raw.get("display")
                if isinstance(raw_name, str) and raw_name.lower() == (
                    canonical.lower() if canonical else ref_text
                ):
                    return candidate
                if isinstance(display, str) and display.lower() == ref_text:
                    return candidate
        return None

    @contextmanager
    def lock(self) -> Iterator[None]:
        with self._mutex:
            yield

    # -- manifests ---------------------------------------------------------
    def list(self) -> list[dict[str, Any]]:
        manifests: list[dict[str, Any]] = []
        root = self.root.resolve()
        for path in self.root.rglob("manifest.json"):
            try:
                relative = path.parent.resolve().relative_to(root)
            except ValueError:
                continue
            if any(part.startswith(".") for part in relative.parts):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError, RecursionError):
                continue
            if not isinstance(data, dict):
                continue
            candidate_ref = f"{'/'.join(relative.parts[:-1])}:{relative.parts[-1]}"
            try:
                _validate_manifest_fields(data, candidate_ref)
            except StoreError:
                continue
            if not data.get("name"):
                continue
            data["_path"] = str(path.parent)
            data["size"] = self._dir_size(path.parent)
            manifests.append(data)
        manifests.sort(
            key=lambda item: (
                item.get("modified_at") if isinstance(item.get("modified_at"), str) else ""
            ),
            reverse=True,
        )
        return manifests

    def read_manifest(self, ref: str) -> dict[str, Any]:
        canonical = normalize_ref(ref)
        path = self.path_for(canonical) / "manifest.json"
        if not path.is_file():
            raise ModelNotFound(f"model {ref!r} not found; run `tfa list` or `tfa pull {ref}`")
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise StoreError(f"corrupt manifest for {ref}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise StoreError(f"corrupt manifest for {ref}: expected a JSON object")
        _validate_manifest_fields(manifest, canonical)
        manifest.setdefault("name", canonical)
        manifest["_path"] = str(path.parent)
        manifest["size"] = self._dir_size(path.parent)
        return manifest

    def _write_manifest_file(
        self, directory: Path, ref: str, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        manifest = dict(manifest)
        manifest["name"] = ref
        manifest.setdefault("version", config.MODEL_SCHEMA_VERSION)
        manifest.setdefault("created_at", now_iso())
        manifest["modified_at"] = now_iso()
        manifest.pop("_path", None)
        manifest.pop("size", None)
        text = json_dumps(manifest, indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=".manifest.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp_name, directory / "manifest.json")
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp_name)
            raise
        return manifest

    def write_manifest(self, ref: str, manifest: dict[str, Any]) -> dict[str, Any]:
        ref = normalize_ref(ref)
        return self._write_manifest_file(self.path_for(ref), ref, manifest)

    # -- lifecycle ---------------------------------------------------------
    def create(
        self,
        ref: str,
        engine: str,
        params: dict[str, Any] | None = None,
        *,
        force: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        ref = normalize_ref(ref)
        with self.lock():
            path = self.path_for(ref)
            if path.exists() and not force:
                raise ModelExists(f"model {ref!r} already exists (use --force to overwrite)")
            manifest = {
                "name": ref,
                "engine": engine,
                "params": _jsonable(params or {}),
                "created_at": now_iso(),
                "modified_at": now_iso(),
                "trained_at": None,
                "metrics": {},
                "data": {},
                "state": {},
                "state_file": None,
                "runs": 0,
                **extra,
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=f".{path.name}.staging-", dir=path.parent))
            backup: Path | None = None
            written = manifest
            try:
                written = self._write_manifest_file(staging, ref, manifest)
                if path.exists():
                    backup = path.with_name(f".{path.name}.backup-{uuid.uuid4().hex}")
                    os.replace(path, backup)
                os.replace(staging, path)
            except BaseException:
                if not path.exists() and backup is not None and backup.exists():
                    os.replace(backup, path)
                    backup = None
                shutil.rmtree(staging, ignore_errors=True)
                raise
            else:
                if backup is not None:
                    shutil.rmtree(backup, ignore_errors=True)
            return written

    def delete(self, ref: str) -> None:
        with self.lock():
            resolved = self.find(ref)
            if resolved is None:
                resolved = self.find_corrupt(ref)
            if resolved is None:
                try:
                    canonical = normalize_ref(ref)
                except StoreError as exc:
                    raise ModelNotFound(f"model {ref!r} not found") from exc
                if not self.path_for(canonical).exists():
                    raise ModelNotFound(f"model {ref!r} not found")
                resolved = canonical
            shutil.rmtree(self.path_for(resolved))

    def copy(self, source: str, destination: str) -> str:
        with self.lock():
            src = self.find(source)
            if src is None:
                raise ModelNotFound(f"model {source!r} not found")
            dst = normalize_ref(destination)
            dst_path = self.path_for(dst)
            if dst_path.exists():
                raise ModelExists(f"model {dst!r} already exists")
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(
                tempfile.mkdtemp(prefix=f".{dst_path.name}.staging-", dir=dst_path.parent)
            )
            try:
                shutil.copytree(self.path_for(src), staging, dirs_exist_ok=True)
                manifest = self.read_manifest(src)
                manifest["name"] = dst
                manifest["created_at"] = now_iso()
                manifest.pop("_path", None)
                manifest.pop("size", None)
                self._write_manifest_file(staging, dst, manifest)
                if dst_path.exists():
                    raise ModelExists(f"model {dst!r} already exists")
                os.replace(staging, dst_path)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            return dst

    def update(self, ref: str, **fields: Any) -> dict[str, Any]:
        with self.lock():
            resolved = self.find(ref)
            if resolved is None:
                raise ModelNotFound(f"model {ref!r} not found")
            manifest = self.read_manifest(resolved)
            manifest.pop("_path", None)
            manifest.pop("size", None)
            for key, value in fields.items():
                manifest[key] = _jsonable(value)
            return self.write_manifest(resolved, manifest)

    # -- engine state ------------------------------------------------------
    def save_engine(
        self,
        ref: str,
        engine,
        *,
        update_manifest: bool = True,
        save_state: bool = True,
        metadata: dict[str, Any] | None = None,
        bump_runs: bool = False,
    ) -> dict[str, Any]:
        with self.lock():
            resolved = self.find(ref) or normalize_ref(ref)
            path = self.path_for(resolved)
            path.mkdir(parents=True, exist_ok=True)
            manifest = (
                self.read_manifest(resolved)
                if self.exists(resolved)
                else {
                    "name": resolved,
                    "engine": engine.name,
                    "params": _jsonable(engine.params),
                    "created_at": now_iso(),
                }
            )
            manifest.pop("_path", None)
            manifest.pop("size", None)
            old_state_file = manifest.get("state_file")
            old_state_rev = manifest.get("state_rev")
            arrays: dict[str, np.ndarray] = {}
            scalars: dict[str, Any] = {}
            new_rev: str | None = None
            if save_state:
                for key, value in engine.to_state().items():
                    if isinstance(value, np.ndarray):
                        arrays[key] = np.asarray(value)
                    else:
                        scalars[key] = _jsonable(value)
                manifest["state"] = scalars
                manifest["state_file"] = "weights.npz" if arrays else None
                manifest["state_rev"] = None
            else:
                manifest["state"] = {}
                manifest["state_file"] = None
                manifest["state_rev"] = None
            manifest["engine"] = manifest.get("engine") or engine.name
            manifest["params"] = _jsonable(engine.params)
            for key, value in (metadata or {}).items():
                manifest[key] = _jsonable(value)
            if bump_runs:
                manifest["runs"] = int(manifest.get("runs") or 0) + 1
            if arrays and update_manifest:
                fd, tmp_name = tempfile.mkstemp(dir=path, prefix=".weights.", suffix=".tmp")
                try:
                    with os.fdopen(fd, "wb") as handle:
                        np.savez_compressed(handle, **arrays)
                    new_rev = f"weights-{uuid.uuid4().hex[:16]}.npz"
                    os.replace(tmp_name, path / new_rev)
                except BaseException:
                    with suppress(OSError):
                        os.unlink(tmp_name)
                    raise
                manifest["state_rev"] = new_rev
            elif arrays:
                manifest["state_rev"] = old_state_rev
            try:
                if update_manifest:
                    manifest["trained_at"] = manifest.get("trained_at") or now_iso()
                    manifest = self.write_manifest(resolved, manifest)
                else:
                    manifest["modified_at"] = now_iso()
                    manifest["size"] = self._dir_size(path)
            except BaseException:
                if new_rev is not None:
                    with suppress(OSError):
                        (path / new_rev).unlink()
                raise
            if update_manifest and new_rev is not None:
                legacy_tmp = path / f".weights-legacy-{uuid.uuid4().hex}.tmp"
                try:
                    try:
                        os.link(path / new_rev, legacy_tmp)
                    except OSError:
                        shutil.copyfile(path / new_rev, legacy_tmp)
                    os.replace(legacy_tmp, path / "weights.npz")
                except OSError:
                    with suppress(OSError):
                        legacy_tmp.unlink()
            if update_manifest:
                stale: set[str] = set()
                if isinstance(old_state_rev, str) and old_state_rev != new_rev:
                    stale.add(old_state_rev)
                if isinstance(old_state_file, str) and old_state_file not in {
                    manifest.get("state_file"),
                    new_rev,
                }:
                    stale.add(old_state_file)
                if not arrays and manifest.get("state_file") is None:
                    stale.add("weights.npz")
                for name in stale:
                    if Path(name).name == name and name not in {".", ".."}:
                        with suppress(OSError):
                            (path / name).unlink()
            return manifest

    def load_engine(self, ref: str, params: dict[str, Any] | None = None):
        with self.lock():
            for attempt in range(2):
                resolved = self.find(ref)
                if resolved is None:
                    corrupt = self.find_corrupt(ref)
                    if corrupt is not None:
                        self.read_manifest(corrupt)
                    raise ModelNotFound(
                        f"model {ref!r} not found; run `tfa list` or `tfa pull {ref}`"
                    )
                try:
                    manifest = self.read_manifest(resolved)
                    engine_name = manifest.get("engine") or manifest.get("catalog") or "auto"
                    effective = dict(manifest.get("params") or {})
                    if params:
                        effective.update(params)
                    engine = build_engine(engine_name, effective)
                    state: dict[str, Any] = dict(manifest.get("state") or {})
                    state_file = manifest.get("state_file")
                    state_rev = manifest.get("state_rev")

                    def checked_state_path(
                        name: Any, label: str, _resolved: str = resolved
                    ) -> Path | None:
                        if name is None:
                            return None
                        if (
                            not isinstance(name, str)
                            or not name
                            or Path(name).name != name
                            or name in {".", ".."}
                        ):
                            raise StoreError(f"invalid {label} for {_resolved}: {name!r}")
                        return self.path_for(_resolved) / name

                    legacy_weights = checked_state_path(state_file, "state_file")
                    active_weights = (
                        checked_state_path(state_rev, "state_rev")
                        if state_rev is not None
                        else legacy_weights
                    )
                    if (
                        legacy_weights is not None
                        and state_rev is None
                        and not legacy_weights.is_file()
                    ):
                        raise StoreError(f"weights file {state_file!r} is missing for {resolved}")
                    if active_weights is not None:
                        if not active_weights.is_file():
                            raise StoreError(
                                f"weights file {active_weights.name!r} is missing for {resolved}"
                            )
                        try:
                            with np.load(active_weights, allow_pickle=False) as data:
                                for key in data.files:
                                    state[key] = data[key]
                        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                            raise StoreError(
                                f"could not read weights for {resolved}: {exc}"
                            ) from exc
                    if state:
                        try:
                            engine.load_state(state)
                        except Exception as exc:  # noqa: BLE001 - surface incompatible stored state
                            raise StoreError(
                                f"stored state for {resolved} is incompatible with the requested "
                                f"params: {exc}"
                            ) from exc
                    return engine, manifest
                except StoreError as exc:
                    message = str(exc)
                    if attempt == 0 and (
                        "is missing" in message or "could not read weights" in message
                    ):
                        continue
                    raise
            raise StoreError(f"could not load weights for {ref}")

    def set_engine_params(self, ref: str, params: dict[str, Any]) -> dict[str, Any]:
        return self.update(ref, params=params)

    # -- misc --------------------------------------------------------------
    def size(self, ref: str) -> int:
        resolved = self.find(ref)
        if resolved is None:
            raise ModelNotFound(f"model {ref!r} not found")
        return self._dir_size(self.path_for(resolved))

    def _dir_size(self, path: Path) -> int:
        total = 0
        try:
            for item in path.rglob("*"):
                if item.is_file():
                    total += item.stat().st_size
        except OSError:
            pass
        return total

    def __len__(self) -> int:
        return len(self.list())

    def __repr__(self) -> str:
        return f"ModelStore(root={self.root!s}, models={len(self)})"
