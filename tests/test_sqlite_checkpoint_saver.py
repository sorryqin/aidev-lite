"""V5.3：SQLiteCheckpointSaver 测试（标准库 sqlite3）。

核心：会话状态持久化到 SQLite，同一 db 文件跨 saver 实例（模拟进程重启）可恢复。
- put / get_tuple 往返，latest 语义。
- 跨实例持久化：新开 saver 读同一文件 → 历史还在。
- 图重启后第二轮沿用第一轮上下文。
- put_writes / pending_writes、delete_thread、线程隔离。
"""

import os
import tempfile
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from aidev_lite_sdk.core.graphs.react.graph import ReActAgentBuilder
from aidev_lite_sdk.models import Decision
from aidev_lite_sdk.packages.model_management.adapter import ScriptedModelAdapter
from aidev_lite_sdk.session.sqlite_checkpoint_saver import SQLiteCheckpointSaver


def tmp_db_path(self) -> str:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    self.addCleanup(os.unlink, path)
    return path


def make_checkpoint(checkpoint_id: str, messages) -> dict:
    return {
        "v": 1,
        "id": checkpoint_id,
        "ts": "2026-01-01T00:00:00Z",
        "channel_values": {"messages": messages},
        "channel_versions": {"messages": 1},
        "versions_seen": {"__start__": {"messages": 1}},
        "updated_channels": ["messages"],
    }


def make_metadata(step: int = 0) -> dict:
    return {"source": "input", "step": step, "parents": {}, "run_id": "run-1"}


def config_for(thread_id: str, checkpoint_id=None) -> dict:
    inner = {"thread_id": thread_id}
    if checkpoint_id:
        inner["checkpoint_id"] = checkpoint_id
    return {"configurable": inner}


def tool_then_final(messages) -> Decision:
    if not isinstance(messages[-1], ToolMessage):
        return Decision(kind="tool", tool_name="echo", tool_input=messages[-1].content)
    return Decision(kind="final", answer=messages[-1].content)


def build_graph(saver):
    builder = ReActAgentBuilder(
        ScriptedModelAdapter(tool_then_final), {"echo": lambda value: value}, max_steps=3
    )
    return builder.build(checkpointer=saver)[0]


class TestSQLiteCheckpointSaver(unittest.TestCase):
    def test_put_then_get_tuple_roundtrip(self) -> None:
        saver = SQLiteCheckpointSaver()
        checkpoint = make_checkpoint("cp-1", [HumanMessage(content="hello")])

        returned = saver.put(config_for("t1"), checkpoint, make_metadata(), {})

        self.assertEqual(returned["configurable"]["checkpoint_id"], "cp-1")
        tup = saver.get_tuple(config_for("t1"))
        self.assertIsNotNone(tup)
        self.assertEqual(tup.config["configurable"]["thread_id"], "t1")
        self.assertEqual(tup.checkpoint["id"], "cp-1")
        self.assertEqual(tup.checkpoint["channel_values"]["messages"][0].content, "hello")
        self.assertEqual(tup.metadata["step"], 0)

    def test_get_tuple_returns_latest_checkpoint(self) -> None:
        saver = SQLiteCheckpointSaver()
        saver.put(config_for("t1"), make_checkpoint("cp-1", [HumanMessage(content="first")]), make_metadata(), {})
        saver.put(config_for("t1"), make_checkpoint("cp-2", [HumanMessage(content="second")]), make_metadata(step=1), {})

        tup = saver.get_tuple(config_for("t1"))

        self.assertEqual(tup.checkpoint["id"], "cp-2")
        self.assertEqual(tup.checkpoint["channel_values"]["messages"][0].content, "second")

    def test_get_tuple_with_explicit_checkpoint_id(self) -> None:
        saver = SQLiteCheckpointSaver()
        saver.put(config_for("t1"), make_checkpoint("cp-1", [HumanMessage(content="first")]), make_metadata(), {})
        saver.put(config_for("t1"), make_checkpoint("cp-2", [HumanMessage(content="second")]), make_metadata(), {})

        tup = saver.get_tuple(config_for("t1", checkpoint_id="cp-1"))

        self.assertEqual(tup.checkpoint["id"], "cp-1")
        self.assertEqual(tup.checkpoint["channel_values"]["messages"][0].content, "first")

    def test_thread_isolation(self) -> None:
        saver = SQLiteCheckpointSaver()
        saver.put(config_for("a"), make_checkpoint("cp-1", [HumanMessage(content="A")]), make_metadata(), {})
        saver.put(config_for("b"), make_checkpoint("cp-1", [HumanMessage(content="B")]), make_metadata(), {})

        self.assertEqual(
            saver.get_tuple(config_for("a")).checkpoint["channel_values"]["messages"][0].content, "A"
        )
        self.assertEqual(
            saver.get_tuple(config_for("b")).checkpoint["channel_values"]["messages"][0].content, "B"
        )

    def test_checkpoints_survive_saver_reopen(self) -> None:
        """同一 db 文件：关掉后新开 saver 实例（模拟进程重启）仍能恢复会话。"""
        db_path = tmp_db_path(self)
        saver = SQLiteCheckpointSaver(db_path)
        saver.put(config_for("t1"), make_checkpoint("cp-1", [HumanMessage(content="hello")]), make_metadata(), {})
        del saver

        reopened = SQLiteCheckpointSaver(db_path)
        tup = reopened.get_tuple(config_for("t1"))

        self.assertIsNotNone(tup)
        self.assertEqual(tup.checkpoint["id"], "cp-1")
        self.assertEqual(tup.checkpoint["channel_values"]["messages"][0].content, "hello")

    def test_graph_resumes_session_after_restart(self) -> None:
        """完整链路：图写入会话 → 新 saver 实例 + 新图（模拟重启）→ 第二轮看到第一轮历史。"""
        db_path = tmp_db_path(self)

        graph1 = build_graph(SQLiteCheckpointSaver(db_path))
        graph1.invoke(
            {"messages": [HumanMessage(content="第一轮")]},
            config=config_for("sess-1"),
        )

        # 重启：全新 saver 实例 + 全新编译图
        graph2 = build_graph(SQLiteCheckpointSaver(db_path))
        result = graph2.invoke(
            {"messages": [HumanMessage(content="第二轮")]},
            config=config_for("sess-1"),
        )

        contents = [m.content for m in result["messages"]]
        self.assertIn("第一轮", contents)
        self.assertIn("第二轮", contents)
        self.assertEqual(result["messages"][-1].content, "第二轮")

    def test_memory_instances_are_isolated(self) -> None:
        """:memory: 实例互不相通（文件持久化才能跨实例恢复）。"""
        saver_a = SQLiteCheckpointSaver()
        saver_b = SQLiteCheckpointSaver()
        saver_a.put(config_for("t1"), make_checkpoint("cp-1", [HumanMessage(content="A")]), make_metadata(), {})

        self.assertIsNone(saver_b.get_tuple(config_for("t1")))

    def test_put_writes_and_pending_writes(self) -> None:
        saver = SQLiteCheckpointSaver()
        returned = saver.put(config_for("t1"), make_checkpoint("cp-1", []), make_metadata(), {})

        saver.put_writes(returned, [("messages", AIMessage(content="delta"))], "task-1")

        tup = saver.get_tuple(config_for("t1"))
        self.assertIsNotNone(tup.pending_writes)
        self.assertEqual(len(tup.pending_writes), 1)
        task_id, channel, value = tup.pending_writes[0]
        self.assertEqual(task_id, "task-1")
        self.assertEqual(channel, "messages")
        self.assertEqual(value.content, "delta")

    def test_delete_thread_removes_checkpoint(self) -> None:
        saver = SQLiteCheckpointSaver()
        saver.put(config_for("t1"), make_checkpoint("cp-1", [HumanMessage(content="hi")]), make_metadata(), {})

        saver.delete_thread("t1")

        self.assertIsNone(saver.get_tuple(config_for("t1")))

    def test_list_returns_checkpoints_desc(self) -> None:
        saver = SQLiteCheckpointSaver()
        saver.put(config_for("t1"), make_checkpoint("cp-1", [HumanMessage(content="a")]), make_metadata(step=0), {})
        saver.put(config_for("t1"), make_checkpoint("cp-2", [HumanMessage(content="b")]), make_metadata(step=1), {})
        saver.put(config_for("t1"), make_checkpoint("cp-3", [HumanMessage(content="c")]), make_metadata(step=2), {})

        listed = list(saver.list(config_for("t1")))

        self.assertEqual([t.checkpoint["id"] for t in listed], ["cp-3", "cp-2", "cp-1"])

    def test_get_next_version_increments(self) -> None:
        saver = SQLiteCheckpointSaver()
        v1 = saver.get_next_version(None, None)
        v2 = saver.get_next_version(v1, None)

        self.assertLess(v1, v2)


if __name__ == "__main__":
    unittest.main()
