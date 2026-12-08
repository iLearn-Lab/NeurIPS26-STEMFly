import logging
import sys
from pathlib import Path
import os

class _ConsoleFilter(logging.Filter):
    def filter(self, record):
        return not getattr(record, "file_only", False)


class AirsimLogger(logging.Logger):
    def __init__(
        self,
        name,
        level,
        filename=None,
        filemode="a",
        stream=None,
        format_str=None,
        dateformat=None,
        style="%",
    ):
        super().__init__(name, level)

        self._formatter = logging.Formatter(format_str, dateformat, style)

        handler = logging.StreamHandler(stream)
        handler.setLevel(level)
        handler.addFilter(_ConsoleFilter())
        handler.setFormatter(self._formatter)
        super().addHandler(handler)
        if filename is not None:
            self.add_filehandler(filename, mode=filemode)

    def add_filehandler(self, log_filename, mode="a"):
        log_path = Path(log_filename).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        for handler in self.handlers:
            if isinstance(handler, logging.FileHandler) and handler.baseFilename == str(log_path):
                return handler
        filehandler = logging.FileHandler(log_path, mode=mode, encoding='utf-8')
        filehandler.setLevel(logging.DEBUG)
        filehandler.setFormatter(self._formatter)
        self.addHandler(filehandler)
        self.setLevel(logging.DEBUG)
        return filehandler


if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
    format_str = "{} - %(asctime)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s".format(
        int(os.environ.get("RANK", -1)),
    )

else:
    format_str = "%(asctime)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"


logger = AirsimLogger(
    name="airsim",
    level=logging.INFO if int(os.environ.get("RANK", -1)) in [-1, 0] else logging.WARNING,
    format_str=format_str,
    stream=sys.stdout,
)
