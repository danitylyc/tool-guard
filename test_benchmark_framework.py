from benchmark_framework import SEED, percentile, zipf_replay


def test_zipf_replay_is_reproducible_and_has_exact_prewarmed_share():
    replay = zipf_replay(requests=1000, key_space=2000, hot_hit_ratio=.9, seed=SEED)
    assert replay == zipf_replay(requests=1000, key_space=2000, hot_hit_ratio=.9, seed=SEED)
    assert sum(value < 128 for value in replay) == 900
    assert len({value for value in replay if value >= 128}) == 100


def test_percentile_uses_nearest_rank():
    assert percentile([1, 2, 3, 4], .5) == 2
    assert percentile([1, 2, 3, 4], .95) == 4
