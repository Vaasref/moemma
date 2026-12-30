"""Schedule shared by the driver and model processes."""
def jobs(config):
    if config["report"] == "full-system":
        for h, p in ((0., 1.), (.5, .5), (0., 0.)):
            for repeat in range(1, config["passes"] + 1):
                yield h, p, "speed", repeat
        return
    yield 0., 1., "native", 1
    for h in config["haste"]:
        for p in config["precision"]:
            yield h, p, "merge", 1
            if h:
                yield h, p, "skip", 1
            yield h, p, "counts", 1
            yield h, p, "questions", 1
