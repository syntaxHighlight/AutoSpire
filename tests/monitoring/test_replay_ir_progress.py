from io import StringIO

from rich.console import Console

from autospire.monitoring.replay_ir_progress import ir_progress


def test_daily_build_progress_has_no_extra_verification_state():
    stream = StringIO()
    with ir_progress(console=Console(file=stream, width=180, color_system=None)) as update:
        update(dict(phase='running', total=74, completed=74, verified=0,
                    pending_verification=71, unpublished=3))
    text = stream.getvalue()
    assert '构建 IR' in text
    assert '待验收' not in text
    assert '独立验收' not in text
    assert '无产物 3' in text
