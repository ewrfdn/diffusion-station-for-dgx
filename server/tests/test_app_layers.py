"""Keep table definitions, request validation and application queries separate."""

import ast
import unittest
from importlib import import_module
from pathlib import Path
from pkgutil import walk_packages

from pydantic import BaseModel

from server.app import controllers, llm, models, schemas, services, utils


class AppLayerTest(unittest.TestCase):
    def test_pydantic_models_belong_in_schemas(self):
        for package in (controllers, llm, models, services, utils):
            for info in walk_packages(package.__path__, package.__name__ + "."):
                module = import_module(info.name)
                for cls in vars(module).values():
                    if isinstance(cls, type) and issubclass(cls, BaseModel) and cls.__module__ == info.name:
                        self.fail(f"Move {info.name}.{cls.__name__} to {schemas.__name__}")

    def test_shared_modules_do_not_depend_on_business_code(self):
        for package in (models, schemas, utils):
            root = Path(package.__file__).parent
            for path in root.rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        # Relative imports may stay inside the package, including
                        # table modules importing their shared Peewee base.
                        depth = len(path.relative_to(root).parts)
                        self.assertLessEqual(node.level, depth, f"{path.name}:{node.lineno}")
                        names = [node.module or ""]
                    elif isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    else:
                        continue
                    for name in names:
                        if name.startswith("server.app."):
                            self.assertEqual(name.split(".")[2], root.name, f"{path.name}:{node.lineno}")
