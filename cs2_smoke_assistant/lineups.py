"""Validated metadata and image storage for manually collected smoke lineups."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from PIL import Image, UnidentifiedImageError

from .database import SUPPORTED_IMAGE_EXTENSIONS

LOGGER = logging.getLogger(__name__)
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class LineupDatabaseError(ValueError):
    """The lineup JSON, metadata, or imported image is invalid."""


@dataclass(frozen=True)
class Lineup:
    """A lineup associated with one recognized map and spawn."""

    id: str
    map_name: str
    spawn_id: str
    name: str
    image_path: Path
    instructions: str | None = None


class LineupDatabase:
    """Lookup interface over validated lineup records."""

    def __init__(self, records: dict[tuple[str, str], tuple[Lineup, ...]]) -> None:
        self._records = records

    def get_lineups(self, map_name: str, spawn_id: str) -> tuple[Lineup, ...]:
        """Return all lineups for the exact recognized map and spawn."""
        return self._records.get((map_name, spawn_id), ())


def load_lineup_database(
    metadata_path: str | Path,
    image_root: str | Path,
) -> LineupDatabase:
    """Load lineups, skipping invalid entries and unreadable/missing images."""
    path = Path(metadata_path)
    if not path.exists():
        return LineupDatabase({})

    document = _read_document(path)
    if not isinstance(document, dict):
        raise LineupDatabaseError(
            f"Lineup database '{path}' must contain a JSON object at the top level."
        )

    root = Path(image_root).resolve()
    records: dict[tuple[str, str], tuple[Lineup, ...]] = {}
    seen_ids: set[str] = set()
    for map_name, spawns in document.items():
        if not _is_identifier(map_name) or not isinstance(spawns, dict):
            LOGGER.warning("Skipping invalid map entry %r in %s.", map_name, path)
            continue
        for spawn_id, spawn_record in spawns.items():
            if not _is_identifier(spawn_id) or not isinstance(spawn_record, dict):
                LOGGER.warning(
                    "Skipping invalid spawn entry %r / %r in %s.",
                    map_name,
                    spawn_id,
                    path,
                )
                continue
            entries = spawn_record.get("lineups")
            if not isinstance(entries, list):
                LOGGER.warning(
                    "Skipping %s / %s: 'lineups' must be a list.",
                    map_name,
                    spawn_id,
                )
                continue

            valid_lineups: list[Lineup] = []
            for entry in entries:
                try:
                    lineup = _parse_lineup_entry(
                        entry,
                        map_name,
                        spawn_id,
                        root,
                        verify_image=True,
                    )
                    if lineup.id in seen_ids:
                        raise LineupDatabaseError(
                            f"Lineup id '{lineup.id}' is duplicated."
                        )
                except LineupDatabaseError as exc:
                    LOGGER.warning(
                        "Skipping invalid lineup for %s / %s: %s",
                        map_name,
                        spawn_id,
                        exc,
                    )
                    continue
                seen_ids.add(lineup.id)
                valid_lineups.append(lineup)
            if valid_lineups:
                records[(map_name, spawn_id)] = tuple(valid_lineups)
    return LineupDatabase(records)


def import_lineup(
    metadata_path: str | Path,
    image_root: str | Path,
    map_name: str,
    spawn_id: str,
    name: str,
    source_image: str | Path,
    instructions: str | None = None,
) -> Lineup:
    """Validate and copy an image, then append its metadata without overwrites."""
    map_name = _validate_identifier(map_name, "map")
    spawn_id = _validate_identifier(spawn_id, "spawn")
    normalized_name = name.strip()
    if not normalized_name:
        raise LineupDatabaseError("Lineup name must not be empty.")
    if instructions is not None and not isinstance(instructions, str):
        raise LineupDatabaseError("Throwing instructions must be text.")
    normalized_instructions = instructions.strip() if instructions else ""

    source = Path(source_image).expanduser()
    if not source.is_file():
        raise LineupDatabaseError(f"Image file does not exist: '{source}'.")
    if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise LineupDatabaseError(
            f"Unsupported image extension '{source.suffix}'. "
            f"Use one of: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}."
        )
    _verify_image(source)

    metadata = Path(metadata_path)
    document = _read_document(metadata) if metadata.exists() else {}
    if not isinstance(document, dict):
        raise LineupDatabaseError(
            f"Lineup database '{metadata}' must contain a JSON object at the top level."
        )
    existing_ids = _validate_document_for_import(document, Path(image_root).resolve())
    map_record = document.setdefault(map_name, {})
    if not isinstance(map_record, dict):
        raise LineupDatabaseError(f"Map entry '{map_name}' must be a JSON object.")
    spawn_record = map_record.setdefault(spawn_id, {"lineups": []})
    if not isinstance(spawn_record, dict):
        raise LineupDatabaseError(
            f"Spawn entry '{map_name}/{spawn_id}' must be a JSON object."
        )
    entries = spawn_record.setdefault("lineups", [])
    if not isinstance(entries, list):
        raise LineupDatabaseError(
            f"Lineups for '{map_name}/{spawn_id}' must be a JSON list."
        )

    root = Path(image_root)
    image_directory = root / map_name / spawn_id
    slug = _slugify(normalized_name)
    suffix = source.suffix.lower()
    lineup_id = slug
    sequence = 2
    target = image_directory / f"{lineup_id}{suffix}"
    while lineup_id in existing_ids or target.exists():
        lineup_id = f"{slug}_{sequence}"
        sequence += 1
        target = image_directory / f"{lineup_id}{suffix}"

    relative_image = f"{map_name}/{spawn_id}/{target.name}"
    entry: dict[str, str] = {
        "id": lineup_id,
        "name": normalized_name,
        "image": relative_image,
    }
    if normalized_instructions:
        entry["instructions"] = normalized_instructions
    entries.append(entry)

    temporary_path: Path | None = None
    copied_image = False
    try:
        metadata.parent.mkdir(parents=True, exist_ok=True)
        image_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=metadata.parent,
            prefix=f".{metadata.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            json.dump(document, temporary, indent=2, ensure_ascii=False)
            temporary.write("\n")
            temporary_path = Path(temporary.name)

        with source.open("rb") as source_file, target.open("xb") as target_file:
            copied_image = True
            shutil.copyfileobj(source_file, target_file)
            shutil.copystat(source, target)
        assert temporary_path is not None
        os.replace(temporary_path, metadata)
    except (OSError, TypeError, ValueError) as exc:
        if copied_image:
            target.unlink(missing_ok=True)
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise LineupDatabaseError(f"Could not import lineup: {exc}") from exc

    return Lineup(
        id=lineup_id,
        map_name=map_name,
        spawn_id=spawn_id,
        name=normalized_name,
        image_path=(root / relative_image).resolve(),
        instructions=normalized_instructions or None,
    )


def _read_document(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LineupDatabaseError(
            f"Lineup database '{path}' contains invalid JSON: {exc}"
        ) from exc
    except UnicodeError as exc:
        raise LineupDatabaseError(
            f"Lineup database '{path}' is not valid UTF-8: {exc}"
        ) from exc
    except OSError as exc:
        raise LineupDatabaseError(f"Could not read lineup database '{path}': {exc}") from exc


def _parse_lineup_entry(
    entry: Any,
    map_name: str,
    spawn_id: str,
    image_root: Path,
    verify_image: bool,
) -> Lineup:
    if not isinstance(entry, dict):
        raise LineupDatabaseError("Each lineup entry must be a JSON object.")
    lineup_id = entry.get("id")
    name = entry.get("name")
    image_value = entry.get("image")
    instructions = entry.get("instructions")
    if not isinstance(lineup_id, str) or not _is_identifier(lineup_id):
        raise LineupDatabaseError("'id' must be a non-empty safe identifier.")
    if not isinstance(name, str) or not name.strip():
        raise LineupDatabaseError("'name' must be a non-empty string.")
    if not isinstance(image_value, str):
        raise LineupDatabaseError("'image' must be a relative image path.")
    if instructions is not None and not isinstance(instructions, str):
        raise LineupDatabaseError("'instructions' must be a string when provided.")

    parts = _validated_image_parts(image_value, map_name, spawn_id)
    image_path = (image_root.joinpath(*parts)).resolve()
    if not image_path.is_relative_to(image_root):
        raise LineupDatabaseError("'image' resolves outside the lineup image directory.")
    if image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise LineupDatabaseError(f"Unsupported image extension in '{image_value}'.")
    if verify_image:
        if not image_path.is_file():
            raise LineupDatabaseError(f"Image file is missing: '{image_path}'.")
        _verify_image(image_path)
    return Lineup(
        id=lineup_id,
        map_name=map_name,
        spawn_id=spawn_id,
        name=name.strip(),
        image_path=image_path,
        instructions=instructions.strip() if instructions and instructions.strip() else None,
    )


def _validated_image_parts(
    image_value: str,
    map_name: str,
    spawn_id: str,
) -> tuple[str, ...]:
    windows_path = PureWindowsPath(image_value)
    parts = image_value.split("/")
    if (
        "\\" in image_value
        or windows_path.is_absolute()
        or windows_path.drive
        or len(parts) != 3
        or any(part in ("", ".", "..") for part in parts)
        or parts[:2] != [map_name, spawn_id]
    ):
        raise LineupDatabaseError(
            "'image' must be a relative '<map>/<spawn>/<filename>' path."
        )
    return tuple(parts)


def _validate_document_for_import(
    document: dict[str, Any],
    image_root: Path,
) -> set[str]:
    """Reject malformed existing metadata before an import can rewrite it."""
    seen_ids: set[str] = set()
    for map_name, spawns in document.items():
        _validate_identifier(map_name, "map in existing lineup database")
        if not isinstance(spawns, dict):
            raise LineupDatabaseError(f"Map entry '{map_name}' must be a JSON object.")
        for spawn_id, spawn_record in spawns.items():
            _validate_identifier(spawn_id, "spawn in existing lineup database")
            if not isinstance(spawn_record, dict):
                raise LineupDatabaseError(
                    f"Spawn entry '{map_name}/{spawn_id}' must be a JSON object."
                )
            entries = spawn_record.get("lineups")
            if not isinstance(entries, list):
                raise LineupDatabaseError(
                    f"Lineups for '{map_name}/{spawn_id}' must be a JSON list."
                )
            for entry in entries:
                lineup = _parse_lineup_entry(
                    entry,
                    map_name,
                    spawn_id,
                    image_root,
                    verify_image=False,
                )
                if lineup.id in seen_ids:
                    raise LineupDatabaseError(
                        f"Lineup id '{lineup.id}' is duplicated in the existing database."
                    )
                seen_ids.add(lineup.id)
    return seen_ids


def _is_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(_IDENTIFIER_PATTERN.fullmatch(value))


def _validate_identifier(value: str, label: str) -> str:
    if not _is_identifier(value):
        raise LineupDatabaseError(
            f"The {label} must use letters, numbers, dots, underscores, or hyphens "
            "and start with a letter or number."
        )
    return value


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
    return slug or "lineup"


def _verify_image(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, SyntaxError, UnidentifiedImageError, ValueError) as exc:
        raise LineupDatabaseError(f"Image '{path}' is invalid or corrupted: {exc}") from exc
