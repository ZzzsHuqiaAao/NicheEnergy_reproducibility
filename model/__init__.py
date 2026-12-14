"""Study-specific training orchestration and fixed-input helpers."""

__all__ = ["train_crc"]


def __getattr__(name):
    if name == "train_crc":
        from .crc import train_crc
        globals()[name] = train_crc
        return train_crc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
