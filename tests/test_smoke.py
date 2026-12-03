from recommender import config


def test_package_installs_and_settings_load() -> None:
    assert config.TOP_N == 10
    assert 0 < config.TEST_FRACTION < 1


def test_data_and_results_folders_sit_in_the_repo_root() -> None:
    assert (config.ROOT / "pyproject.toml").is_file()
    assert config.DATA_DIR.is_relative_to(config.ROOT)
    assert config.RESULTS_DIR.parent == config.ROOT
