import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


SCHEMA = 'restyledh-mask-filter-v1'
VERSION = 1
DEFAULT_POLICY = dict(max_hole_ratio=0.6, max_component_ratio=0.3,
                      max_local_ratio=0.8, local_window=256)
_POLICY_KEYS = set(DEFAULT_POLICY)


def validate_policy(policy, size_wh=None):
    if not isinstance(policy, dict) or set(policy) != _POLICY_KEYS:
        raise ValueError('Mask policy must define exactly ' + ', '.join(sorted(_POLICY_KEYS)))
    result = {}
    for name in ('max_hole_ratio', 'max_component_ratio', 'max_local_ratio'):
        value = policy[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{name} must be a finite ratio in (0, 1]')
        value = float(value)
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f'{name} must be a finite ratio in (0, 1]')
        result[name] = value
    window = policy['local_window']
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError('local_window must be a positive integer')
    if size_wh is not None:
        if len(size_wh) != 2 or any(isinstance(value, bool) or not isinstance(value, int) or value < 1
                                    for value in size_wh):
            raise ValueError('Mask size_wh must contain positive integer width and height')
        if window > min(size_wh):
            raise ValueError('local_window cannot exceed the resized mask dimensions')
    result['local_window'] = window
    return result


def mask_metrics(hole, window=256):
    array = np.asarray(hole)
    if array.ndim != 2 or not array.size:
        raise ValueError('Expected a nonempty two-dimensional hole mask')
    if isinstance(window, bool) or not isinstance(window, int) or not 0 < window <= min(array.shape):
        raise ValueError('window must be a positive integer within the mask dimensions')
    binary = np.ascontiguousarray(array != 0, dtype=np.uint8)
    pixels = binary.size
    area = int(np.count_nonzero(binary))
    if not area:
        return dict(hole_ratio=0.0, largest_component_ratio=0.0, max_local_ratio=0.0)
    _, _, components, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    largest = int(components[1:, cv2.CC_STAT_AREA].max())
    depth = cv2.CV_32S if pixels <= np.iinfo(np.int32).max else cv2.CV_64F
    integral = cv2.integral(binary, sdepth=depth)
    local = (integral[window:, window:] - integral[:-window, window:]
             - integral[window:, :-window] + integral[:-window, :-window])
    return dict(hole_ratio=area / pixels, largest_component_ratio=largest / pixels,
                max_local_ratio=float(local.max()) / (window * window))


def mask_rejection_reasons(metrics, policy):
    policy = validate_policy(policy)
    values = [metrics.get(name) for name in ('hole_ratio', 'largest_component_ratio', 'max_local_ratio')]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1
           for value in values):
        raise ValueError('Mask metrics must contain finite ratios in [0, 1]')
    reasons = []
    if metrics['hole_ratio'] == 0:
        reasons.append('empty_mask')
    if metrics['hole_ratio'] > policy['max_hole_ratio']:
        reasons.append('total_hole_area')
    if metrics['largest_component_ratio'] > policy['max_component_ratio']:
        reasons.append('large_connected_component')
    if metrics['max_local_ratio'] > policy['max_local_ratio']:
        reasons.append('dense_local_hole')
    return reasons


def mask_is_acceptable(metrics, policy):
    return not mask_rejection_reasons(metrics, policy)


def mask_source_fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        path = Path(path)
        info = path.stat()
        digest.update(f'{path.resolve()}\0{info.st_size}\0{info.st_mtime_ns}\n'.encode())
    return digest.hexdigest()


def load_mask_filter_manifest(path, paths=None, size_wh=None):
    raw = Path(path).read_bytes()
    manifest = json.loads(raw)
    if manifest.get('schema') != SCHEMA or manifest.get('version') != VERSION:
        raise ValueError('Unsupported training mask-filter manifest')
    recorded_size = manifest.get('size_wh')
    policy = validate_policy(manifest.get('policy'), recorded_size)
    if recorded_size is None:
        raise ValueError('Mask-filter manifest is missing size_wh')
    if size_wh is not None and list(size_wh) != recorded_size:
        raise ValueError('Mask-filter manifest resolution differs from actual training masks')
    fingerprint = manifest.get('source_fingerprint')
    if not isinstance(fingerprint, str) or len(fingerprint) != 64 or any(
            value not in '0123456789abcdef' for value in fingerprint):
        raise ValueError('Mask-filter manifest is missing a valid source fingerprint')
    total, count = manifest.get('total_masks'), manifest.get('accepted_masks')
    accepted = manifest.get('accepted_paths')
    if (isinstance(total, bool) or not isinstance(total, int) or total < 1
            or isinstance(count, bool) or not isinstance(count, int) or not 0 < count <= total
            or not isinstance(accepted, list) or len(accepted) != count
            or any(not isinstance(item, str) or not Path(item).is_absolute()
                   or str(Path(item).resolve()) != item for item in accepted)
            or len(set(accepted)) != count):
        raise ValueError('Mask-filter manifest needs a nonempty, unique absolute accepted mask pool')
    if paths is not None:
        paths = list(paths)
        resolved = [str(Path(item).resolve()) for item in paths]
        if len(paths) != total or len(set(resolved)) != total:
            raise ValueError('Mask-filter source pool size/uniqueness differs from the manifest')
        if not set(accepted).issubset(resolved):
            raise ValueError('Mask-filter manifest includes masks outside the source pool')
        if mask_source_fingerprint(paths) != fingerprint:
            raise ValueError('Mask source files changed since the filter manifest was built')
    config = dict(schema=SCHEMA, version=VERSION, manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  size_wh=list(recorded_size), policy=policy, source_fingerprint=fingerprint,
                  total_masks=total, accepted_masks=count)
    return list(accepted), config
