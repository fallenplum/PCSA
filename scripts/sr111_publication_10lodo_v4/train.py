"""Run the exact V3 recovery-capable source trainer with V4 boundaries."""
import importlib.util

from . import common as c

path = c.ROOT / "scripts/sr111_physical_value_v3/train.py"
module_spec = importlib.util.spec_from_file_location(__package__ + "._inherited_train", path)
trainer = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(trainer)
fit = trainer.fit
configuration = trainer.configuration

if __name__ == "__main__":
    trainer.main()
