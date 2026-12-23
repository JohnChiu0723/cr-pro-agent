from cr_agent.loop.engine import only_deck_cards
from cr_agent.state.schemas import CardSlot

DECK = ("archers", "arrows", "fireball", "giant", "knight", "mini_pekka", "minions", "musketeer")


def test_lit_slot_that_is_not_a_deck_card_cannot_be_played_yet():
    # 實機紀錄：補牌動畫中讀成沒有名字或別張牌，卻是亮的。
    hand = (CardSlot(0, "knight", 3, True), CardSlot(1, None, 0, True),
            CardSlot(2, "inferno_dragon", 4, True), CardSlot(3, "giant", 5, False))
    seen = only_deck_cards(hand, DECK)
    assert [(slot.index, slot.name, slot.ready) for slot in seen] == [
        (0, "knight", True), (1, None, False), (2, None, False), (3, "giant", False)]


def test_unknown_deck_changes_nothing():
    hand = (CardSlot(0, None, 0, True),)
    assert only_deck_cards(hand, ()) == hand
