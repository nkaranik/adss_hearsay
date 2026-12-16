from src.evaluation.robustness import _stable_seed

def test_robustness_seed_is_stable_and_specific():
    assert _stable_seed(42, "tau_noise", .1) == _stable_seed(42, "tau_noise", .1)
    assert _stable_seed(42, "tau_noise", .1) != _stable_seed(42, "tau_noise", .2)
