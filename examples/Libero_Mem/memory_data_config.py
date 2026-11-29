"""Vanilla LIBERO transforms with FrameSamp memory passthrough."""

from examples.Libero.custom_data_config import LiberoDataConfig
from gr00t.data.memory_transform import MemoryPassthroughTransform


class LiberoMemMemoryTransform(MemoryPassthroughTransform):
    memory_name = "LIBERO-Mem"


class LiberoMemMemoryDataConfig(LiberoDataConfig):
    def transform(self):
        transforms = super().transform()
        original = transforms.transforms[-1]
        transforms.transforms[-1] = LiberoMemMemoryTransform(
            **{name: getattr(original, name) for name in type(original).model_fields}
        )
        return transforms
