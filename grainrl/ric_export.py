"""Write a designed motor as an openMotor .ric file, so the design can be opened in the openMotor GUI
(File > Open) and inspected / simulated there. Nozzle, propellant and settings come from the fixture the
design was simulated with; only the grains are replaced. Own implementation of the .ric YAML layout used by
openMotor 0.6.x (a mapping with data / type / version)."""
from __future__ import annotations

import copy
import numbers
from pathlib import Path

import yaml

RIC_VERSION = (0, 6, 2)
_MOTOR_FILE_TYPE = 3
_FILETYPE_TAG = "tag:yaml.org,2002:python/object/apply:uilib.fileIO.fileTypes"
_TUPLE_TAG = "tag:yaml.org,2002:python/tuple"


class _FileType:
    pass


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(_FileType, lambda d, _: d.represent_sequence(_FILETYPE_TAG, [_MOTOR_FILE_TYPE]))
_Dumper.add_representer(tuple, lambda d, v: d.represent_sequence(_TUPLE_TAG, list(v)))


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "tolist"):
        return _plain(v.tolist())
    if isinstance(v, (bool, str)) or v is None:
        return v
    if isinstance(v, numbers.Integral):
        return int(v)
    if isinstance(v, numbers.Real):
        return float(v)
    return v


def motor_with_grains(fixture_data: dict, grains: list[dict]) -> dict:
    data = copy.deepcopy(fixture_data)
    data["grains"] = grains
    data.get("config", {}).pop("igniterPressure", None)       # key of old versions, not part of 0.6.x
    return data


def write_ric(path, fixture_data: dict, grains: list[dict]) -> Path:
    content = {"data": _plain(motor_with_grains(fixture_data, grains)), "type": _FileType(),
               "version": RIC_VERSION}
    p = Path(path)
    with p.open("w", encoding="utf-8") as fh:
        yaml.dump(content, fh, Dumper=_Dumper)
    return p
