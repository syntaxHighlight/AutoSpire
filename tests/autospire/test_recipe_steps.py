from __future__ import annotations

from autospire.recipes import RecipeAction
from autospire.representation.recipe_steps import forced_recipe_action
from tests.autospire.conftest import native_decision, native_step


def test_single_candidate_is_forced_even_for_selection_operations() -> None:
    finish = RecipeAction("finish_selection", 0, ())
    forced = native_decision("forced", [[0]], actions=(finish,))
    forced_after = native_decision("forced_after", [[0]], actions=(finish,), previous=forced)
    assert forced_recipe_action(forced) == 0
    assert not native_step(forced, forced_after, 0).has_choice
    cancel = RecipeAction("cancel", 1, ())
    decision = native_decision("decision", [[0]], actions=(finish, cancel))
    decision_after = native_decision("decision_after", [[0]], actions=(finish,), previous=decision)
    assert forced_recipe_action(decision) is None
    assert native_step(decision, decision_after, 1).has_choice
