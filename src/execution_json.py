"""Canonical JSON routines used by the existing P3.6 local runner."""
import hashlib
import json


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError('Non-finite JSON number')

    if isinstance(data, bytes):
        data = data.decode('utf-8', errors='strict')
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid_constant)
