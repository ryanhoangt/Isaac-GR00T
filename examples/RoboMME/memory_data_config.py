"""RoboMME data configuration with shared visual memory passthrough."""

from examples.RoboMME.custom_data_config import RoboMMEDataConfig
from gr00t.data.memory_transform import MEMORY_KEYS as MEMORY_KEYS, MemoryPassthroughTransform


class RoboMMEMemoryTransform(MemoryPassthroughTransform):
    memory_name = "RoboMME"


class RoboMMEMemoryDataConfig(RoboMMEDataConfig):
    """Same current views, instruction, state/actions and normalization as vanilla."""

    def transform(self):
        transforms = super().transform()
        original = transforms.transforms[-1]
        transforms.transforms[-1] = RoboMMEMemoryTransform(
            **{name: getattr(original, name) for name in type(original).model_fields}
        )
        return transforms
