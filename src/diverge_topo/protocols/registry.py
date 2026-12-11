"""协议注册表。"""

from __future__ import annotations

PROTOCOL_REGISTRY: dict[str, type] = {}


def register_protocol(name: str):
    def decorator(cls):
        PROTOCOL_REGISTRY[name] = cls
        cls.registry_name = name
        return cls

    return decorator
