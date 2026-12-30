from unittest.mock import MagicMock, Mock

import pytest
import torch

from examples.chat import console, NemoFormat, parse_args


pytestmark = pytest.mark.nogpu


@pytest.fixture
def failed_chat(monkeypatch):
    monkeypatch.setattr("moemma.runtime.worker_memory.footprint", lambda path, mtp: (64 << 20, 0))
    args = parse_args(["-m", "local", "-tps"])
    error = torch.OutOfMemoryError("60 MiB")
    events = [{"stage": "error", "eos": True, "error": error}]
    generator = Mock()
    generator.num_remaining_jobs.side_effect = [1, 0]
    generator.iterate.return_value = events
    config = Mock(eos_token_id_list=[])
    cache = Mock(max_num_tokens=131072)
    load = Mock(return_value=(None, config, cache, Mock(), None, None, None))
    monkeypatch.setattr(console, "KeyReader", MagicMock)
    monkeypatch.setattr(console, "Streamer_rich", MagicMock())
    monkeypatch.setattr(console, "Job", Mock())
    monkeypatch.setattr(NemoFormat, "stop_conditions", Mock(return_value=[]))
    monkeypatch.setattr(NemoFormat, "format_ids", Mock(return_value=[1, 2]))
    monkeypatch.setattr(console, "read_input_ptk", Mock(side_effect=["test", "/save session", "/x"]))
    save = Mock()
    monkeypatch.setattr(console, "save_session", save)

    def run():
        console.main(args, load_model=load, generator_factory=Mock(return_value=generator))

    return args, run, save, generator


def test_interactive_error_does_not_save_failed_turn(failed_chat, capsys):
    args, run, save, generator = failed_chat
    generator.num_remaining_jobs.side_effect = [1, 0, 0, 1, 0]
    success = dict(identifier=0, eos=True, eos_reason="stop_token", text="drawing",
                   prompt_tokens=2, cached_tokens=2, new_tokens=1, time_prefill=0, time_generate=1)
    generator.iterate.side_effect = [[success, {"stage": "cleanup"}], generator.iterate.return_value]
    console.Streamer_rich.return_value.__enter__.return_value.all_text = "drawing"
    console.read_input_ptk.side_effect = ["first", "failed", "/save session", "/x"]
    run()
    assert "60 MiB" in capsys.readouterr().out
    assert save.call_args.args[-1] == [("first", "drawing")]


def test_prompt_error_propagates(failed_chat):
    args, run, _, _ = failed_chat
    args.prompt = "test"
    with pytest.raises(torch.OutOfMemoryError, match="60 MiB"):
        run()
