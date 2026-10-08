import json
from pathlib import Path

from autospire.training.rl.report import report


def save(output: Path, name: str, data: object) -> None:
    (output / name).write_text(json.dumps(data))


def episode(*, victory: bool = False, truncated: bool = False) -> dict[str, object]:
    return {"character": "Ironclad", "seed": "seed", "victory": victory,
            "floors": 4, "truncated": truncated}


def game(*, kind: str = "SMITH", decision: str = "rest_site") -> dict[str, object]:
    return {"character": "Ironclad", "seed": "stuck-seed",
            "actions": [["move", "node"], ["choose_option", "smith-ref"],
                        ["select_cards", "finish"], ["choose_option", "smith-ref"],
                        ["select_cards", "finish"]],
            "last_response": {"autospire": {
                "state": {"decision": decision, "context": {"act": 1, "floor": 7}},
                "choices": [{"kind": kind, "action": "choose_option",
                             "context": "rest_site", "ref": "smith-ref"}]}}}


def test_latest_incomplete_evaluation_does_not_replace_complete_comparison(tmp_path: Path) -> None:
    save(tmp_path, "metrics.json", [{"round": 2, "actions": 12, "episodes": 3}])
    save(tmp_path, "baseline.json", {"complete": True, "episodes": [episode(), episode()]})
    save(tmp_path, "evaluation-000001.json", {"complete": True,
                                              "episodes": [episode(victory=True), episode()]})
    save(tmp_path, "comparison-000001.json", {
        "macro": {"floors": {"baseline": 4, "candidate": 5, "delta": 1,
                             "interval": [-1, 3]}},
        "characters": {"Ironclad": {"games": 2}}, "minimum_games": 20,
        "verdict": "insufficient_evidence", "truncated_games": {"baseline": 0, "candidate": 0}})
    save(tmp_path, "evaluation-000002.json", {
        "complete": False, "episodes": [episode(truncated=True)], "jobs": [1, 2, 3],
        "errors": [{"games": [game()]}]})
    # Even a comparison artifact from a mismatched/incomplete evaluation must not be selected.
    save(tmp_path, "comparison-000002.json", {"verdict": "improved"})
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    text = report(tmp_path)
    assert "已完成 2 轮，12 个完整游戏动作，3 局训练游戏" in text
    assert "最近完整比较为第 1 轮" in text
    assert "通关：初始 0/2，当前 1/2" in text
    assert "区间 [-1.00, 3.00]" in text
    assert "Ironclad 2；判定最低要求 20 局/角色" in text
    assert "第 2 轮评估未完成，已结束 1/3 局" in text
    assert "预算截断 1 局" in text
    assert "这批部分结果不与上面的完整比较混用" in text
    assert "4/5 个动作（80.0%" in text
    assert "Ironclad / stuck-seed，第 1 幕/第 7 层：2 次" in text
    assert "升级取消次数未记录" in text
    assert "奖励跳过率" in text
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}


def test_update_ratios_use_action_deltas_and_distinguish_rejected_kl(tmp_path: Path) -> None:
    save(tmp_path, "resolved-config.json", {"ppo": {"epochs": 2, "minibatch_size": 4,
                                                    "target_kl": 0.02}})
    save(tmp_path, "metrics.json", [
        {"round": 1, "actions": 5, "minibatch_updates": 2, "kl_early_stop": 1,
         "stopping_kl": 0.06, "approximate_kl": 0.005, "value_error_rmse": 0.1,
         "returns_std": 0.2, "explained_variance": 0.5, "explained_variance_defined": 1},
        {"round": 2, "actions": 14, "minibatch_updates": 3, "kl_early_stop": 0,
         "stopping_kl": 0,
         "approximate_kl": 0.006, "value_error_rmse": 0.3, "returns_std": 0.2,
         "explained_variance_defined": 0}])
    text = report(tmp_path)
    assert "KL 提前停止 1/2 轮（50%）" in text
    assert "minibatch 更新 5/10（50.0%" in text
    assert "minibatch KL 范围 0.0600–0.0600" in text
    assert "1.5×target_kl=0.0300" in text
    assert "approximate KL 范围 0.0050–0.0060" in text
    assert "不包含触发停止而被拒绝" in text
    assert "价值解释率均值 0.500（1 轮有定义，1 轮明确不可定义）" in text
    assert "RMSE/回报标准差均值 1.000" in text


def test_only_last_ten_rounds_are_summarized(tmp_path: Path) -> None:
    save(tmp_path, "resolved-config.json", {"ppo": {"epochs": 2, "minibatch_size": 2}})
    rows = [{"round": index, "actions": index * 4, "minibatch_updates": 4,
             "kl_early_stop": int(index == 1)} for index in range(1, 12)]
    save(tmp_path, "metrics.json", rows)
    text = report(tmp_path)
    assert "最近 10 轮；KL 提前停止 0/10" in text
    assert "更新 40/40（100.0%" in text


def test_zero_return_variance_and_missing_data_are_explicit(tmp_path: Path) -> None:
    save(tmp_path, "metrics.json", [{"round": 1, "returns_std": 0, "value_error_rmse": 0,
                                     "explained_variance_defined": 0}])
    text = report(tmp_path)
    assert "明确不可定义" in text
    assert "回报标准差为零或近零，比例不可定义" in text
    assert "尚无完整配对比较" in text
    assert "更新比例未记录" in text
    assert "尚无候选评估记录" in text


def test_loop_requires_rest_site_smith_reference_and_repeated_empty_cancel(tmp_path: Path) -> None:
    wrong_ref = game()
    wrong_ref["actions"] = [["choose_option", "different"], ["select_cards", "finish"]] * 3
    save(tmp_path, "evaluation-000003.json", {
        "complete": False, "episodes": [], "errors": [{"games": [
            game(kind="HEAL"), game(decision="event"), wrong_ref]}]})
    text = report(tmp_path)
    assert "循环未记录" in text
    assert "已确认 3 局" not in text


def test_guard_counters_are_unknown_when_old_fields_are_absent(tmp_path: Path) -> None:
    save(tmp_path, "evaluation-000001.json", {"complete": True, "episodes": [
        {**episode(), "smith_cancellations": 2, "smith_reentry_blocks": 1},
        {**episode(), "seed": "other"}], "errors": [{"games": [
            {**episode(), "smith_cancellations": 999, "smith_reentry_blocks": 999}]}]})
    text = report(tmp_path)
    assert "升级取消 2 次（1/2 局有记录）" in text
    assert "再次进入升级被屏蔽 1 次（1/2 局有记录）" in text
    assert "999" not in text


def test_new_run_and_unreadable_or_partial_json_do_not_crash(tmp_path: Path) -> None:
    missing = tmp_path / "new"
    text = report(missing)
    assert "已完成 未记录 轮" in text
    assert not missing.exists()
    (tmp_path / "metrics.json").write_text("[")
    (tmp_path / "evaluation-000001.json").write_text('{"complete":')
    (tmp_path / "comparison-000001.json").write_text("null")
    assert "尚无已完成训练轮次" in report(tmp_path)
