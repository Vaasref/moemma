"""Use optional local work to reduce late returns before requesting a join."""

STEP_US = (0, 10, 20)
WAIT = -1


class LayerFeedback:
    def __init__(self):
        self.action = 0
        self.sent = 0
        self.sampled = 0
        self.cooldown = 0.
        self.reset_samples()

    def reset_samples(self):
        self.base = self.base_missed = 0.
        self.extra = self.extra_missed = 0.

    def observe(self, requested, missed):
        if self.sampled == WAIT:
            return
        if self.sampled == 0:
            self.cooldown = max(0., self.cooldown - requested)
            self.base += requested
            self.base_missed += missed
        else:
            self.extra += requested
            self.extra_missed += missed
        if self.base >= 8 and self.extra >= 8:
            if self.extra_missed * self.base >= self.base_missed * self.extra:
                self.cooldown = 16.
            self.reset_samples()

    def update(self, requested, missed, debt):
        if requested:
            self.observe(requested, missed)
            if debt <= 1.e-10:
                if self.action == WAIT or self.cooldown:
                    self.action = 0
                elif debt <= -.5:
                    self.action = max(0, self.action - 1)
            elif self.cooldown or debt >= 1.5:
                self.action = WAIT
            elif self.action == self.sampled and missed:
                if self.action == len(STEP_US) - 1:
                    self.action = WAIT
                elif self.action != WAIT:
                    self.action += 1
        # The next copy describes the action already issued, before this update.
        self.sampled = self.sent
        self.sent = self.action
        return self.action == WAIT
