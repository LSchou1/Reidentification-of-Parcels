"""README.md must only show commands the scripts accept: python -m pytest -q unit_test/test_readme_commands.py."""

from contextlib import redirect_stderr
import importlib
import io
from pathlib import Path
import re
import shlex
import unittest

ROOT = Path(__file__).resolve().parent.parent
COMMAND = re.compile(r"python ([a-z_]+)\.py\b([^`\n]*)")


def readme_commands():
    text = "\n".join(path.read_text(encoding="utf-8") for path in
                     (ROOT / "README.md", ROOT.parent / "README.md"))
    return [(script, shlex.split(arguments, posix=False)) for script, arguments in COMMAND.findall(text)]


class ReadmeCommandTest(unittest.TestCase):
    def test_every_readme_command_parses_with_the_current_script(self):
        commands = readme_commands()
        self.assertGreater(len({script for script, _ in commands}), 4)
        for script, argv in commands:
            with self.subTest(command=f"python {script}.py {' '.join(argv)}"):
                self.assertTrue((ROOT / f"{script}.py").is_file(), f"{script}.py does not exist")
                stderr = io.StringIO()
                try:
                    with redirect_stderr(stderr):
                        importlib.import_module(script).parse_arguments(argv)
                except SystemExit:
                    self.fail(stderr.getvalue().strip().splitlines()[-1])

    def test_readme_paths_exist(self):
        for script, argv in readme_commands():
            for flag, value in zip(argv, argv[1:]):
                if flag in ("--empty-conveyor", "--conveyor-transform", "--settings", "--manifest",
                            "--greyscale-settings", "--background") \
                        and not value.startswith("Empty-Conveyor") and "MyData" not in value:
                    with self.subTest(path=value):
                        path = ROOT / value
                        if flag in ("--empty-conveyor", "--background"):
                            self.assertIn("data", path.resolve().parts,
                                          f"{value} must reference local data, not tracked source")
                        else:
                            self.assertTrue(path.exists(), f"{value} (used by {script}.py) does not exist")


if __name__ == "__main__":
    unittest.main()
