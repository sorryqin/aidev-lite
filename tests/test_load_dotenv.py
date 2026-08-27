"""启动自动读取 .env：`OpenAICompatibleAdapter.from_env()` 用 os.getenv 读
进程环境变量，但 .env 只是磁盘文本不会自动进环境——此前要手动 export。

对齐目标：把 OPENAI_* 写进 .env / .env.example 即可生效，启动不用自己输入。
手写解析（标准库），延续项目零第三方依赖风格（不引入 python-dotenv）。
"""

import os
import tempfile
import unittest

from aidev_lite_platform.api.app import _load_dotenv


class TestLoadDotenv(unittest.TestCase):
    def setUp(self) -> None:
        # 清理被测变量，避免宿主环境残留影响断言
        self._saved = {}
        for key in ("OPENAI_TEST_KEY", "OPENAI_TEST_KEEP"):
            self._saved[key] = os.environ.pop(key, None)

    def tearDown(self) -> None:
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    @staticmethod
    def _write_env(content: str) -> str:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False)
        tmp.write(content)
        tmp.close()
        return tmp.name

    # ------------------------------------------------------------------ 解析
    def test_loads_key_value_pairs(self) -> None:
        """KEY=VALUE 解析进 os.environ。"""
        path = self._write_env("OPENAI_TEST_KEY=sk-hello\n")
        _load_dotenv(path)
        self.assertEqual(os.environ.get("OPENAI_TEST_KEY"), "sk-hello")

    def test_skips_comments_and_blanks(self) -> None:
        """注释行 / 空行跳过，不报错。"""
        path = self._write_env("# 这是注释\n\nOPENAI_TEST_KEY=abc\n")
        _load_dotenv(path)
        self.assertEqual(os.environ.get("OPENAI_TEST_KEY"), "abc")

    def test_strips_quotes(self) -> None:
        """值带引号时去掉引号（OpenAI key 常包引号防 shell 解释）。"""
        path = self._write_env('OPENAI_TEST_KEY="sk-123"\n')
        _load_dotenv(path)
        self.assertEqual(os.environ.get("OPENAI_TEST_KEY"), "sk-123")

    def test_handles_export_prefix(self) -> None:
        """兼容 'export KEY=VALUE' 写法（有人直接把 shell 行贴进来）。"""
        path = self._write_env("export OPENAI_TEST_KEY=sk-export\n")
        _load_dotenv(path)
        self.assertEqual(os.environ.get("OPENAI_TEST_KEY"), "sk-export")

    # ------------------------------------------------------------------ 优先级
    def test_does_not_override_existing_env(self) -> None:
        """已有环境变量优先级更高，.env 不覆盖（与主流 dotenv 行为一致）。"""
        os.environ["OPENAI_TEST_KEEP"] = "from-shell"
        path = self._write_env("OPENAI_TEST_KEEP=from-dotenv\n")
        _load_dotenv(path)
        self.assertEqual(os.environ["OPENAI_TEST_KEEP"], "from-shell")

    # ------------------------------------------------------------------ 兜底
    def test_missing_file_is_noop(self) -> None:
        """指定路径不存在：静默返回，不报错。"""
        _load_dotenv("/nonexistent/path/.env")

    def test_falls_back_to_env_example(self) -> None:
        """默认参数找不到 .env 时回退 .env.example（key 可直接写在里面）。"""
        old_cwd = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with open(f"{tmp}/.env.example", "w", encoding="utf-8") as f:
                    f.write("OPENAI_TEST_KEY=from-example\n")
                os.chdir(tmp)
                _load_dotenv()  # 默认参数：找 .env → 没有 → 回退 .env.example
                self.assertEqual(os.environ.get("OPENAI_TEST_KEY"), "from-example")
        finally:
            os.chdir(old_cwd)

    def test_custom_path_does_not_fall_back(self) -> None:
        """显式传路径时不做 .env.example 回退（避免误读模板）。"""
        old_cwd = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with open(f"{tmp}/.env.example", "w", encoding="utf-8") as f:
                    f.write("OPENAI_TEST_KEY=from-example\n")
                os.chdir(tmp)
                _load_dotenv(f"{tmp}/.env")
                self.assertIsNone(os.environ.get("OPENAI_TEST_KEY"))
        finally:
            os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
