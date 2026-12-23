from types import SimpleNamespace

from cr_agent.perception.detector import Detection, SupplementedDetector


class Fake:
    weights_path = "x.pt"
    imgsz = 896

    def __init__(self, names, found):
        self._model, self.found = SimpleNamespace(names=dict(enumerate(names))), found

    def load(self):
        pass

    def detect(self, frame):
        return self.found


def box(name, conf, bbox, side="ally"):
    return Detection(name, "unit", side, conf, 0.0, 0.0, bbox)


OLD = ["ally_giant", "enemy_giant", "ally_knight"]
NEW = OLD + ["ally_ronin", "enemy_ronin"]


def names(base, extra):
    return sorted(d.name for d in SupplementedDetector(Fake(OLD, base), Fake(NEW, extra)).detect(None))


def test_only_cards_the_base_never_learned_come_from_the_extra_model():
    base = [box("knight", .9, (.1, .1, .1, .1))]
    extra = [box("giant", .99, (.5, .5, .1, .1)), box("ronin", .8, (.7, .7, .1, .1))]
    assert names(base, extra) == ["knight", "ronin"]


def test_overlap_keeps_the_more_confident_reading_even_with_very_different_sizes():
    small = (.12, .12, .03, .03)
    assert names([box("giant", .5, (.1, .1, .1, .1))], [box("ronin", .8, small)]) == ["ronin"]
    assert names([box("giant", .9, (.1, .1, .1, .1))], [box("ronin", .8, small)]) == ["giant"]


def test_weights_without_new_cards_are_refused():
    import pytest

    with pytest.raises(ValueError):
        SupplementedDetector(Fake(OLD, []), Fake(OLD, [])).load()
