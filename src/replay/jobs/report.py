"""Build per-source progress and result reports."""

from typing import Any


def source_report(source: dict[str, Any], package: dict[str, Any] | None = None,
                  *, reused: bool = False, **updates: Any) -> dict[str, Any]:
    report = dict(run_hash=source["run_hash"], source_win_label=source.get("win"),
                  compile_status="failed", verification_status="not_run", replay_status="not_run",
                  native_result=None, completed_combats=0, actions=0,
                  external_actions=0, automatic_actions=0, search_attempts=0, reused=reused, native_launches=0,
                  failure_at=None, failure_kind=None, search_backtracks=0,
                  compile_seconds=0, verification_seconds=0, replay_seconds=0, elapsed_seconds=0)
    if package is not None:
        end, verified, compilation = (package["program"]["metadata"]["end"], package["verification"],
                                      package["compilation"])
        kind = end["kind"]
        report.update(compile_status="partial" if kind == "prefix" else "complete",
                      verification_status="passed" if verified["guarantees"]["independent_replay"] else "not_run",
                      native_result=verified["native_result"],
                      end=kind, coverage=end["at"], actions=verified["actions"],
                      external_actions=verified["external_actions"],
                      automatic_actions=verified["automatic_actions"],
                      completed_combats=verified["completed_combats"], error=compilation["error"],
                      search_attempts=compilation["search_attempts"], failure_at=compilation["failure_at"],
                      failure_kind=compilation.get("failure_kind"),
                      search_backtracks=compilation.get("search_backtracks", 0))
        if 'search_reuse' in compilation:
            report['search_reuse'] = compilation['search_reuse']
        if not reused:
            report.update(compile_seconds=compilation["timings"]["compile"],
                          verification_seconds=compilation["timings"]["verification"])
    return report | updates
