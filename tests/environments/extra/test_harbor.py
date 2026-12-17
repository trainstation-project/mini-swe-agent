import asyncio
import threading
from types import SimpleNamespace

import pytest

from minisweagent.environments.extra.harbor import HarborEnvironment
from minisweagent.exceptions import Submitted


class LocalSandbox:
    """Runs commands like a sandbox exec: in a shell that keeps the command line in its arguments while it runs."""

    async def exec(self, command, timeout_sec=None):
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        return SimpleNamespace(stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode)


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)


@pytest.mark.parametrize(
    ("command", "kwargs", "output", "returncode"),
    [
        ('sleep 1234 & pkill -f "sleep 1234"; echo alive', {}, "alive\n", 0),
        ("echo $PAGER; cat; pwd", {"env": {"PAGER": "cat"}, "cwd": "/tmp"}, "cat\n/tmp\n", 0),
        ("echo not run", {"cwd": "/does/not/exist"}, "No such file or directory", 1),
        ("echo started; sleep 5", {"timeout": 1}, "started\n", -1),
    ],
)
def test_harbor_environment_execute(loop, command, kwargs, output, returncode):
    result = HarborEnvironment(harbor_environment=LocalSandbox(), loop=loop, **kwargs).execute({"command": command})
    assert output in result["output"] and result["returncode"] == returncode
    assert ("not run" not in result["output"]) and (bool(result["exception_info"]) == (returncode == -1))


def test_harbor_environment_submit(loop):
    with pytest.raises(Submitted) as e:
        HarborEnvironment(harbor_environment=LocalSandbox(), loop=loop).execute(
            {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT; echo patch"}
        )
    assert e.value.messages[0]["extra"]["submission"] == "patch\n"
