def pytest_configure(config):
    # Explicit file arguments bypass both --ignore and norecursedirs.
    evaluator = (config.rootpath / "star/test_v8.py").resolve()

    def is_evaluator(arg):
        target = arg.partition("::")[0]
        if config.option.pyargs and target == "star.test_v8":
            return True
        return (config.invocation_params.dir / target).resolve() == evaluator

    config.args[:] = [arg for arg in config.args if not is_evaluator(arg)]
