import pytest

from autospire.mlx_model import recipe_steps


def test_choice_evidence_retains_the_domains_given_to_the_policy() -> None:
    domains = ((0, 2), ("submit", 1), ("submit",))

    assert recipe_steps.bind_choice_prefixes((2, 1), domains) == (
        ((), (0, 2), 2),
        ((2,), ("submit", 1), 1),
        ((2, 1), ("submit",), "submit"),
    )


def test_choice_evidence_rejects_action_outside_the_published_domain() -> None:
    with pytest.raises(recipe_steps.RecipeError, match="published choice"):
        recipe_steps.bind_choice_prefixes((1,), ((0, 2), ("submit",)))
