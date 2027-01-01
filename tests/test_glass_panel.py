import dataclasses
import math
import os
import string
from itertools import pairwise, product

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRect, Qt  # noqa: E402
from PySide6.QtGui import QFontMetricsF  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QWidget  # noqa: E402

from tilelens.solver.movegen import SearchResult  # noqa: E402
from tilelens.state.controller import HELD, NO_TILE, WAITING, Snapshot, Status  # noqa: E402
from tilelens.state.memory import Coverage  # noqa: E402
from tilelens.ui.design import DARK, LIGHT, SHADOW_BLEED, Appearance, set_reduce_motion  # noqa: E402
from tilelens.ui.glass_panel import GlassPanel, age_text, view_of  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def still(qapp):
    set_reduce_motion(True)
    yield
    set_reduce_motion(False)


@pytest.fixture(scope="module")
def plays():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from ui_gallery import ctx

    return ctx.featured_moves()


def snap(plays, n=3, **kw) -> Snapshot:
    result = SearchResult(list(plays[:n]), True, 100, 0.01)
    base = dict(
        status=Status.READY,
        detail="",
        result=result,
        coverage=Coverage.FULL,
        published_at=1.0,
    )
    base.update(kw)
    return Snapshot(**base)


def many(plays, n):
    return [
        dataclasses.replace(plays[i % 3], word=f"WORD{chr(65 + i)}", score=90 - i) for i in range(n)
    ]


def shown(panel):
    return [
        (c.index, c.rank.rank, c.move_shown.word) for c in panel.cards if c.move_shown is not None
    ]


def test_view_maps_every_state(plays):
    ready = view_of(snap(plays))
    assert len(ready.moves) == 3 and ready.notice is None and not ready.skeleton
    assert view_of(None).setup
    reading = view_of(Snapshot(Status.READING, "Reading"))
    assert reading.skeleton and reading.working and not reading.moves
    solving = view_of(Snapshot(Status.SOLVING, "Searching"))
    assert solving.skeleton and solving.working
    empty = view_of(snap(plays, 0, detail="No legal placement"))
    assert empty.empty is not None and empty.empty[0] == "No legal placement"
    assert view_of(snap(plays, 0, detail="Rack is empty")).empty[0] == "Rack is empty"
    partial = view_of(snap(plays, coverage=Coverage.PARTIAL))
    assert partial.notice is not None and partial.notice.kind == "info"
    assert "Zoom out" in partial.notice.text
    assert "behind" in view_of(snap(plays, coverage=Coverage.PARTIAL), framed=True).notice.text
    check = view_of(Snapshot(Status.CHECK, "3 squares to check"))
    assert check.notice.do == "check" and check.notice.kind == "warning"
    perm = view_of(Snapshot(Status.NOT_VISIBLE, "Screen Recording permission is missing"))
    assert perm.notice.kind == "error" and perm.notice.do == "permission"
    assert view_of(Snapshot(Status.PAUSED, "Paused")).notice.do == "pause"
    held = view_of(snap(plays, detail=HELD, held=1))
    assert held.notice.do == "release" and held.held == 1
    assert held.notice.text.startswith("Holding play 2.")
    stuck = view_of(Snapshot(Status.CHECK, "Solver stopped: boom"))
    assert stuck.notice.kind == "error" and stuck.tone == "error"
    assert view_of(snap(plays, detail=WAITING)).caption.startswith("This suggestion")


def test_notice_priority_is_error_then_answer_then_info(plays):
    unsure = (("rack", 6, "O", ("O", "Q")),)
    s = snap(plays, notice="looks like O", unsure=unsure, coverage=Coverage.PARTIAL)
    assert view_of(s).notice.kind == "warning"
    err = view_of(Snapshot(Status.NOT_VISIBLE, "permission"), note="Confirm rack tile 3")
    assert err.notice.kind == "error"
    assert view_of(None, note="Confirm rack tile 3").notice.kind == "warning"


def test_panel_cards_selection_and_signals(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays), 1, 0.2)
    panel.show()
    shown = [c for c in panel.cards if c.move_shown is not None]
    assert len(shown) == 3
    assert panel.cards[1].selected and not panel.cards[0].selected
    assert panel.cards[1].expanded and not panel.cards[0].expanded
    assert panel.updated.text() == "Updated just now"
    got = []
    panel.card_clicked.connect(got.append)
    QTest.mouseClick(panel.cards[2], Qt.MouseButton.LeftButton)
    assert got == [2]
    assert panel.height() >= panel.layout().minimumSize().height()
    panel.close()


def test_the_arrows_replace_the_cards_with_the_next_three_plays(qapp, plays):
    panel = GlassPanel()
    s = snap(many(plays, 8), 8)
    panel.show_snapshot(s, 0, 0.1)
    panel.show()
    pager = panel.pager
    turned, clicked = [], []
    panel.page_turned.connect(turned.append)
    panel.card_clicked.connect(clicked.append)
    assert pager.range.text() == "1 to 3"
    assert not pager.prev.isEnabled() and pager.next.isEnabled()
    pager.next.click()
    assert shown(panel) == [(3, 4, "WORDD"), (4, 5, "WORDE"), (5, 6, "WORDF")]
    assert pager.range.text() == "4 to 6" and pager.range.accessibleName() == "Plays 4 to 6 of 8"
    assert pager.prev.isEnabled() and pager.next.isEnabled()
    assert panel.cards[1].accessibleName().startswith("Play 5: WORDE")
    QTest.mouseClick(panel.cards[1], Qt.MouseButton.LeftButton)
    assert clicked == [4]
    pager.next.click()
    assert shown(panel) == [(6, 7, "WORDG"), (7, 8, "WORDH")]
    assert pager.range.text() == "7 to 8" and not pager.next.isEnabled()
    pager.next.click()
    pager.prev.click()
    pager.prev.click()
    assert turned == [3, 6, 3, 0] and shown(panel)[0] == (0, 1, "WORDA")
    panel.close()


def test_the_page_follows_the_selection_and_a_new_position(qapp, plays):
    panel = GlassPanel()
    s = snap(many(plays, 9), 9, pid="a")
    panel.show_snapshot(s, 0, 0.1)
    panel.pager.next.click()
    panel.show_snapshot(s, 0, 0.2)
    assert panel.pager.range.text() == "4 to 6", "a refresh keeps the page"
    longer = snap(many(plays, 12), 12, pid="a")
    panel.show_snapshot(longer, 0, 0.2)
    assert panel.pager.range.text() == "4 to 6"
    panel.show_snapshot(longer, 8, 0.2)
    assert panel.pager.range.text() == "7 to 9" and panel.cards[2].selected
    panel.pager.next.click()
    panel.show_snapshot(snap(many(plays, 12), 12, pid="b"), 0, 0.1)
    assert panel.pager.range.text() == "1 to 3" and panel.cards[0].selected
    panel.pager.next.click()
    panel.show_snapshot(Snapshot(Status.READING, "Reading"), 0)
    assert panel.pager.isHidden()
    panel.show_snapshot(s, 0, 0.1)
    assert panel.pager.range.text() == "1 to 3"
    panel.close()


def test_a_held_play_stays_held_on_its_own_card(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(many(plays, 9), 9, detail=HELD, held=1), 1, 0.1)
    assert [not c.lock.isHidden() for c in panel.cards] == [False, True, False]
    panel.pager.next.click()
    assert all(c.lock.isHidden() and not c.selected for c in panel.cards)
    panel.set_compact(True)
    assert "2 of 9 · holding" in panel._bar.where.text()
    panel.set_compact(False)
    panel.pager.prev.click()
    assert not panel.cards[1].lock.isHidden() and panel.cards[1].selected
    panel.close()


def test_captions_fit_beside_the_arrows(qapp, plays):
    panel = GlassPanel()
    states = [
        {},
        dict(detail=WAITING),
        dict(detail="Updating"),
        dict(coverage=Coverage.PARTIAL),
        dict(coverage=Coverage.TRACKING),
        dict(result=SearchResult(many(plays, 9), False, 100, 0.01)),
    ]
    panel.show()
    for scale in (0.85, 1.0, 1.35):
        panel.set_scale(scale)
        for state in states:
            panel.show_snapshot(snap(many(plays, 9), 9, **state), 0, 0.1)
            text = panel.subtitle.text()
            room = panel.subtitle.width()
            assert QFontMetricsF(panel.subtitle.font()).horizontalAdvance(text) <= room, text
    panel.close()


def test_one_card_and_no_cards(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays, 1), 0, 0.1)
    assert [c.isHidden() for c in panel.cards] == [False, True, True]
    panel.show_snapshot(snap(plays, 0, detail="No legal placement"), 0)
    assert all(c.isHidden() for c in panel.cards) and not panel.empty.isHidden()
    panel.close()


def test_banner_actions_emit_the_right_signal(qapp, plays):
    panel = GlassPanel()
    seen = []
    for name in ("check_clicked", "calibrate_clicked", "release_clicked", "rescan_clicked"):
        getattr(panel, name).connect(lambda n=name: seen.append(n))
    panel.settings_clicked.connect(lambda: seen.append("settings_clicked"))

    panel.show_snapshot(Snapshot(Status.CHECK, "2 squares to check"), 0)
    panel.banner.action.click()
    panel.show_snapshot(snap(plays, detail=HELD, held=0), 0)
    panel.banner.action.click()
    panel.show_snapshot(Snapshot(Status.NOT_VISIBLE, "Board not found"), 0)
    panel.banner.action.click()
    panel.show_snapshot(Snapshot(Status.CHECK, "Board size changed; recalibrate"), 0)
    panel.banner.action.click()
    panel.show_snapshot(Snapshot(Status.NOT_VISIBLE, "Screen Recording permission is missing"), 0)
    panel.banner.action.click()
    assert seen == [
        "check_clicked",
        "release_clicked",
        "rescan_clicked",
        "calibrate_clicked",
        "settings_clicked",
    ]
    perm = []
    panel.permission_clicked.connect(lambda: perm.append(1))
    panel.banner.action.click()
    assert perm == [1] and seen.count("settings_clicked") == 1
    panel.close()


def test_pause_button_and_menu_actions(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays), 0, 0.1)
    seen = []
    panel.pause_clicked.connect(lambda: seen.append("pause"))
    panel.rescan_clicked.connect(lambda: seen.append("rescan"))
    panel.settings_clicked.connect(lambda: seen.append("settings"))
    panel.calibrate_clicked.connect(lambda: seen.append("calibrate"))
    panel.pause_btn.click()
    for key in ("rescan", "settings", "calibrate", "pause"):
        panel.menu.rows[key].click()
    assert seen == ["pause", "rescan", "settings", "calibrate", "pause"]
    panel.show_snapshot(Snapshot(Status.PAUSED, "Paused"), 0)
    assert panel.pause_btn.icon_name == "play"
    panel.close()


def test_letter_keys_answer_an_unsure_tile(qapp, plays):
    panel = GlassPanel()
    unsure = (("cell", (22, 33), "S", ("S", "B", "5")),)
    panel.show_snapshot(snap(plays, unsure=unsure, notice="Square looks like S"), 0, 0.1)
    keys = [k for k in panel.chip_btns if not k.isHidden()]
    assert [k.text() for k in keys] == ["S", "B", "5"]
    got = []
    panel.chip_clicked.connect(lambda *a: got.append(a))
    keys[1].clicked.emit()
    assert got == [("cell", (22, 33), "B")]
    panel.show_snapshot(snap(plays), 0, 0.1)
    assert panel.chip_row.isHidden()
    panel.close()


def test_letter_keys_offer_a_blank(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays, unsure=(("cell", (2, 3), "C", ("C", "c")),)), 0, 0.1)
    keys = [k for k in panel.chip_btns if not k.isHidden()]
    assert [k.text() for k in keys] == ["C", "C blank"]
    assert keys[1].accessibleName() == "Letter C, a blank tile"
    got = []
    panel.chip_clicked.connect(lambda *a: got.append(a))
    keys[1].clicked.emit()
    assert got == [("cell", (2, 3), "c")]
    panel.close()


RACK = ("rack", 2, "O", ("O", "Q", "G"))
CELL = ("cell", (7, 7), "C", ("C", "c", "G", "g"))
NO_LETTERS = ("cell", (7, 7), "", ())


def tap(key):
    QTest.mouseClick(key, Qt.MouseButton.LeftButton)


def answers(panel):
    got = []
    panel.chip_clicked.connect(lambda *a: got.append(a))
    return got


@pytest.mark.parametrize("question", [RACK, CELL, NO_LETTERS])
@pytest.mark.parametrize("material", [LIGHT, DARK])
@pytest.mark.parametrize("scale", [0.85, 1.0, 1.5])
def test_every_answer_is_two_clicks_away(qapp, plays, question, material, scale):
    panel = GlassPanel()
    panel.set_material(material)
    panel.set_scale(scale)
    panel.show_snapshot(snap(plays, unsure=(question,)), 0, 0.1)
    panel.show()
    got, kind, where = answers(panel), *question[:2]
    tap(panel.none_key)
    assert got == [(kind, where, NO_TILE)]
    letters = string.ascii_uppercase + ("?" if kind == "rack" else string.ascii_lowercase)
    size = panel.size()
    for i in range(len(letters)):
        at = panel.all_key.mapTo(panel, QPoint(0, 0))
        tap(panel.all_key)
        key = panel.letter_board.keys[i]
        box = QRect(key.mapTo(panel, QPoint(0, 0)), key.size())
        assert panel.rect().contains(box) and key.isVisible() and key.width() >= key.height() * 0.8
        assert panel.size() == size and panel.all_key.mapTo(panel, QPoint(0, 0)) == at
        tap(key)
        assert got[-1] == (kind, where, letters[i])
        assert panel.letter_board.isHidden() and not panel.cards[0].isHidden()
    assert len(got) == 1 + len(letters)
    panel.close()


@pytest.mark.parametrize("normal", [True, False])
@pytest.mark.parametrize("scale", [0.85, 1.0, 1.5])
def test_the_widest_row_of_letters_fits(qapp, plays, scale, normal):
    panel = GlassPanel()
    panel.set_scale(scale)
    panel.show_snapshot(snap(plays, unsure=(("cell", (7, 7), "I", ("I",)),)), 0, 0.1)
    panel.show()
    width = panel.sizeHint().width()
    letters = ("M", "W", "m", "w", "Q") if normal else tuple("mwqgo")
    panel.show_snapshot(snap(plays, unsure=(("cell", (7, 7), letters[0], letters),)), 0, 0.1)
    keys = [k for k in panel.chip_btns if not k.isHidden()]
    assert tuple(k.answer for k in keys) == letters[: 4 if normal else 3]
    boxes = [QRect(k.mapTo(panel, QPoint(0, 0)), k.size()) for k in keys]
    assert all(panel.rect().contains(box) for box in boxes)
    assert all(a.right() < b.left() for a, b in pairwise(boxes))
    assert all(k.width() >= k.sizeHint().width() for k in keys)
    assert panel.sizeHint().width() == width
    panel.close()


def test_the_answer_keys_never_take_the_focus(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays, unsure=(CELL,)), 0, 0.1)
    panel.show()
    assert panel.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
    board = panel.letter_board
    for key in (*panel.chip_btns, panel.all_key, panel.none_key, *board.normal, *board.blank):
        assert key.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert key.accessibleName()
    panel.close()


def test_all_letters_stay_open_until_the_question_is_gone(qapp, plays):
    panel = GlassPanel()
    question = snap(plays, unsure=(CELL, RACK))
    panel.show_snapshot(question, 0, 0.1)
    assert panel.more_label.text() == "2 to answer"
    tap(panel.all_key)
    assert not panel.letter_board.isHidden() and panel.cards[0].isHidden()
    # a look that settles in between does not close it, and nothing shows beside it
    panel.show_snapshot(Snapshot(Status.SOLVING, "Searching", unsure=(CELL, RACK)), 0)
    assert not panel.letter_board.isHidden()
    assert all(sk.isHidden() for sk in panel.skeletons)
    panel.show_snapshot(Snapshot(Status.READING, "Reading"), 0)
    assert panel.letter_board.isHidden() and panel.more_row.isHidden()
    panel.show_snapshot(question, 0, 0.1)
    assert not panel.letter_board.isHidden()
    tap(panel.all_key)
    assert panel.letter_board.isHidden() and not panel.cards[0].isHidden()
    tap(panel.all_key)
    panel.show_snapshot(snap(plays, unsure=(RACK,)), 0, 0.1)
    assert panel.letter_board.isHidden() and panel.more_label.text() == ""
    tap(panel.all_key)
    panel.show_snapshot(snap(plays), 0, 0.1)
    assert panel.letter_board.isHidden() and panel.more_row.isHidden()
    assert not panel.cards[0].isHidden()
    panel.close()


def test_the_arrows_are_away_while_all_letters_are_open(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(many(plays, 8), 8, unsure=(CELL,)), 0, 0.1)
    panel.pager.next.click()
    tap(panel.all_key)
    assert panel.pager.isHidden() and panel.subtitle.text() == "Which letter does the tile show?"
    tap(panel.all_key)
    assert panel.pager.range.text() == "4 to 6" and not panel.pager.isHidden()
    assert [i for i, _, _ in shown(panel)] == [3, 4, 5]
    panel.close()


def test_compact_mode(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays), 0, 0.1)
    panel.show()
    full_height = panel.height()
    flips = []
    panel.compact_changed.connect(flips.append)
    panel.set_compact(True)
    panel.set_compact(True)
    assert panel.is_compact() and flips == [True]
    assert panel.height() < full_height
    assert panel.glass_size()[1] == 44
    got, clicked = [], []
    panel.play_stepped.connect(got.append)
    panel.card_clicked.connect(clicked.append)
    panel._bar.next.click()
    assert got == [1]
    panel.show_snapshot(snap(plays), 2, 0.1)
    panel._bar.next.click()
    panel._bar.prev.click()
    assert got == [1, 0, 1]
    assert "3 of 3" in panel._bar.where.text()
    panel.show_snapshot(snap(many(plays, 5), 5), 2, 0.1)
    panel._bar.next.click()
    assert got[-1] == 3 and not clicked
    panel.show_snapshot(snap(many(plays, 5), 5), 3, 0.1)
    assert panel._bar.word.text() == "WORDD" and "4 of 5" in panel._bar.where.text()
    panel.show_snapshot(Snapshot(Status.CHECK, "2 squares to check"), 0)
    assert panel.glass_size()[1] == 44 and not panel._bar.status.isHidden()
    panel.set_compact(False)
    assert not panel.is_compact() and flips == [True, False]
    assert panel.height() > 44 + 2 * 16
    panel.close()


def test_the_compact_dot_says_that_a_tile_needs_an_answer(qapp, plays):
    panel = GlassPanel()
    panel.set_compact(True)
    panel.show_snapshot(snap(plays, unsure=(("rack", 4, "O", ("O", "Q")),)), 0, 0.1)
    assert panel._bar.dot.tone == "warn" and panel._bar.dot.text() == "Check one tile"
    panel.show_snapshot(snap(plays), 0, 0.1)
    assert panel._bar.dot.tone == "ok"
    panel.close()


def test_compact_with_a_single_play_has_no_arrows(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays, 1), 0, 0.1)
    panel.set_compact(True)
    assert not panel._bar.next.isEnabled() and not panel._bar.prev.isEnabled()
    panel.close()


def test_nothing_moves_while_a_result_shows(qapp, plays):
    set_reduce_motion(False)
    panel = GlassPanel()
    panel.show_snapshot(Snapshot(Status.READING, "Aligning"), 0)
    panel.show()
    assert panel.pill.spinning and not panel.calm
    panel.show_snapshot(snap(plays), 0, 0.1)
    assert not panel.pill.spinning and panel.calm
    assert not any(sk.isVisible() for sk in panel.skeletons)
    panel.show_snapshot(snap(plays, detail="Updating"), 0, 0.1)
    assert not panel.pill.spinning
    panel.close()


def test_long_words_and_three_digit_scores_do_not_widen_the_panel(qapp, plays):
    big = [
        dataclasses.replace(m, word=w, score=s)
        for m, w, s in zip(
            plays,
            ("ELECTROMAGNETIC", "COMPREHENSIVELY", "UNDERSTANDINGLY"),
            (128, 104, 99),
            strict=True,
        )
    ]
    panel = GlassPanel()
    width = panel.width()
    panel.show_snapshot(snap(big), 0, 0.1)
    panel.show()
    assert panel.width() == width
    card = panel.cards[0]
    assert card.points.geometry().right() <= card.width()
    assert card.word.geometry().right() < card.points.geometry().left()
    assert card.points.text() == "128 pts"
    panel.set_compact(True)
    assert panel.width() == width
    assert panel._bar.points.geometry().right() <= panel._bar.width()
    panel.close()


def test_scale_changes_the_width_and_keeps_the_contents_inside(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays), 0, 0.1)
    panel.show()
    base = panel.width()
    panel.set_scale(1.3)
    assert panel.scale == pytest.approx(1.3) and panel.width() > base
    assert panel.height() >= panel.layout().minimumSize().height()
    panel.set_scale(0.5)
    assert panel.scale == pytest.approx(0.85) and panel.width() < base
    panel.close()


def test_stale_age_changes_the_footer_tone(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays), 0, 0.5)
    panel.show()
    panel.set_age(30)
    assert panel.updated.text() == age_text(30) == "Updated 30 s ago"
    assert panel._footer.isVisibleTo(panel)
    assert age_text(0.2) == "Updated just now" and age_text(200) == "Updated 3 min ago"
    assert age_text(None) == ""
    panel.close()


def test_dismissed_notice_stays_dismissed_until_it_changes(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays, coverage=Coverage.PARTIAL), 0, 0.1)
    assert not panel.banner.isHidden()
    panel.banner.close_button.click()
    assert panel.banner.isHidden()
    panel.show_snapshot(snap(plays, coverage=Coverage.PARTIAL), 0, 0.2)
    assert panel.banner.isHidden()
    panel.show_snapshot(snap(plays), 0, 0.2)
    panel.show_snapshot(snap(plays, coverage=Coverage.PARTIAL), 0, 0.2)
    assert not panel.banner.isHidden()
    panel.close()


def test_setup_card_actions_follow_the_checklist(qapp):
    panel = GlassPanel()
    panel.show_snapshot(None, 0)
    assert not panel.setup.isHidden() and panel.pause_btn.isHidden()
    got = []
    panel.calibrate_clicked.connect(lambda: got.append("calibrate"))
    panel.settings_clicked.connect(lambda: got.append("settings"))
    panel.set_setup(True, True, None)
    panel.setup.button.click()
    panel.set_setup(True, False, None)
    panel.setup.button.click()
    panel.set_setup(False, True, None)
    panel.setup.button.click()
    assert got == ["calibrate", "settings", "settings"]
    assert panel.setup.rows["capture"].state is False
    panel.close()


def test_hooks_compose_and_follow_the_appearance(qapp, plays):
    panel = GlassPanel()
    assert panel.backdrop is not None
    shown = []
    panel.on_shown = shown.append
    asked = []
    panel.backdrop = lambda win_id, radius, dark: asked.append(dark) or True
    panel.show_snapshot(snap(plays), 0, 0.1)
    panel.show()
    assert shown and asked
    app = Appearance("dark")
    panel.bind_appearance(app)
    assert panel.material.name == "dark"
    app.set_mode("light")
    assert panel.material.name == LIGHT.name
    assert panel.glass_material.name == LIGHT.name
    app.set_mode("dark")
    assert panel.material is DARK
    panel.close()


def test_auto_place_beside_the_board_and_remembers_a_drag(qapp, plays):
    panel = GlassPanel()
    panel.show_snapshot(snap(plays), 0, 0.1)
    panel.show()
    region = (100, 100, 900, 700)
    board = (120, 140, 560, 480)
    rack = (160, 640, 480, 60)
    screen = (0, 0, 1600, 900)
    found = panel.auto_place(region, board, rack, screen)
    assert found.side == "right"
    gx, gy = panel.pos().x() + SHADOW_BLEED, panel.pos().y() + SHADOW_BLEED
    assert (gx, gy) == (found.x, found.y) and found.x >= 680
    panel.move(300, 300)
    panel.moved_by_user.emit(QPoint(316, 316))
    panel.user_moved = True
    again = panel.auto_place(region, board, rack, screen)
    assert again.side == "user" and (again.x, again.y) == (316, 316)
    panel.reset_user_position()
    assert not panel.user_moved
    panel.close()


@pytest.mark.parametrize("coverage", [Coverage.FULL, Coverage.PARTIAL])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("complete", [False, True])
def test_panel_reports_search_and_coverage_on_every_page(qapp, plays, coverage, compact, complete):
    panel = GlassPanel()
    panel.set_compact(compact)
    panel.show()
    moves = many(plays, 8)
    for count, selected in [(3, 0), (5, 0), (5, 3), (8, 7)]:
        result = SearchResult(moves[:count], complete, 100, 0.01)
        panel.show_snapshot(snap(plays, result=result, coverage=coverage), selected)
        if compact and complete:
            assert panel._bar.notice.isHidden()
            assert panel._bar.where.isVisible()
            continue
        label = panel._bar.notice if compact else panel.subtitle
        assert label.isVisible()
        assert ("found so far" in label.text()) == (not complete)
        assert ("in view" in label.text()) == (coverage == Coverage.PARTIAL)
        if not complete:
            assert QFontMetricsF(label.font()).horizontalAdvance(label.text()) <= label.width()
    panel.close()


@pytest.mark.parametrize("scale", [0.85, 1.0, 1.5])
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("coverage", [Coverage.FULL, Coverage.PARTIAL, Coverage.TRACKING])
@pytest.mark.parametrize("complete", [True, False])
def test_play_details_stay_visible_with_search_status(
    qapp, plays, scale, compact, coverage, complete
):
    from tilelens.ui.cards import where_text

    panel = GlassPanel()
    panel.set_scale(scale)
    panel.set_compact(compact)
    panel.show()
    for word in ("OX", "QUIZZIFICATIONS", "W" * 15):
        moves = [dataclasses.replace(plays[i % 3], word=word, score=128) for i in range(30)]
        result = SearchResult(moves, complete, 100, 0.01)
        for held in (True, False):
            lines = []
            for at in (0, 29):
                state = snap(
                    plays,
                    result=result,
                    coverage=coverage,
                    held=at if held else None,
                    detail=HELD if held else "",
                )
                panel.show_snapshot(state, at)
                qapp.processEvents()
                if compact:
                    bar = panel._bar
                    place = where_text(moves[at]).rsplit(" · ", 1)[0]
                    assert bar.where.text() == f"{at + 1} of 30 · {'holding' if held else place}"
                    lines.append(bar.where.text())
                    labels = [bar.word, bar.where]
                    if not complete:
                        labels.append(bar.notice)
                        assert "found so far" in bar.notice.text()
                    else:
                        assert bar.notice.isHidden()
                else:
                    labels = [panel.cards[at % 3].word, panel.subtitle]
                    assert ("found so far" in panel.subtitle.text()) == (not complete)
                assert labels[0].text() == word
                for label in labels:
                    assert label.isVisible()
                    assert (
                        QFontMetricsF(label.font()).horizontalAdvance(label.text()) <= label.width()
                    ), label.text()
            if compact:
                assert lines[0] != lines[1]
    panel.close()


@pytest.mark.parametrize("coverage", [Coverage.FULL, Coverage.PARTIAL, Coverage.TRACKING])
@pytest.mark.parametrize("compact", [True, False])
def test_empty_interrupted_search_is_inconclusive(qapp, plays, coverage, compact):
    panel = GlassPanel()
    panel.set_compact(compact)
    panel.show()
    panel.show_snapshot(snap(plays, result=SearchResult([], False, 0, 0), coverage=coverage), 0)
    title = panel._bar.status if compact else panel.empty.title
    assert title.isVisible() and "Search incomplete" in title.text()
    assert "No word fits" not in panel.empty.reason.text()
    panel.close()


# which clicks place a play

LEFT, RIGHT, MIDDLE = (
    Qt.MouseButton.LeftButton,
    Qt.MouseButton.RightButton,
    Qt.MouseButton.MiddleButton,
)
NO_KEYS = Qt.KeyboardModifier.NoModifier
TARGETS = [0, 1, 2, "word"]  # a card by its place on the panel, or the word of the compact bar


class Pointer:
    """A mouse over a panel that is on show. Its events go through the window as real ones do:
    to the widget under the pointer, or to the widget that the button went down on."""

    def __init__(self, panel, raw, n):
        self.panel, self.window, self.raw = panel, panel.windowHandle(), raw
        self.moves = many(raw, n)
        self.placed, self.held = [], []
        panel.card_clicked.connect(self.placed.append)
        panel.play_stepped.connect(self.held.append)

    def show(self, moves=None, pid="a", selected=None, **kw):
        moves = self.moves if moves is None else moves
        selected = self.panel._selected if selected is None else selected
        self.panel.show_snapshot(snap(moves, len(moves), pid=pid, **kw), selected, 0.1)
        QApplication.processEvents()

    def target(self, name):
        return self.panel._bar.word if name == "word" else self.panel.cards[name]

    def index(self, name):
        """The place in the list of the play that the target shows."""
        return self.panel._selected if name == "word" else self.panel.cards[name].index

    def on(self, widget, at=None):
        if not isinstance(widget, QWidget):
            widget = self.target(widget)
        return widget.mapTo(self.panel, widget.rect().center() if at is None else at)

    def press(self, at, button=LEFT):
        QTest.mousePress(self.window, button, NO_KEYS, at)

    def release(self, at, button=LEFT):
        QTest.mouseRelease(self.window, button, NO_KEYS, at)

    def move(self, at):
        QTest.mouseMove(self.window, at)

    def click(self, at, button=LEFT):
        self.press(at, button)
        self.release(at, button)


@pytest.fixture
def mouse(qapp, plays):
    panels = []

    def make(target=0, n=8, selected=0, scale=1.0, **kw):
        panel = GlassPanel()
        panels.append(panel)
        panel.set_scale(scale)
        panel.set_compact(target == "word")
        panel.show_snapshot(snap(many(plays, n), n, pid="a", **kw), selected, 0.1)
        panel.show()
        qapp.processEvents()
        return Pointer(panel, plays, n)

    yield make
    for panel in panels:
        panel.menu.hide()
        panel.close()


@pytest.fixture
def dialog(qapp):
    """A modal dialog that is open."""
    window = QDialog()
    window.setModal(True)
    window.show()
    qapp.processEvents()
    yield window
    window.close()
    qapp.processEvents()


@pytest.mark.parametrize("scale", [0.85, 1.0, 1.5])
@pytest.mark.parametrize("selected", [0, 4])
def test_only_a_click_on_the_word_of_the_compact_bar_places(mouse, scale, selected):
    m = mouse("word", selected=selected, scale=scale)
    bar, word = m.panel._bar, m.panel._bar.word
    rect = QRect(m.on(word, QPoint(0, 0)), word.size())
    counts = {True: 0, False: 0}
    for x, y in product(
        range(bar.x(), bar.x() + bar.width(), 3), range(bar.y(), bar.y() + bar.height())
    ):
        inside = rect.contains(QPoint(x, y))
        m.click(QPoint(x, y))
        assert m.placed == [selected] * inside, (x, y, rect)
        counts[inside] += 1
        m.placed.clear()
        m.panel.set_compact(True)  # an arrow at the end opens the full panel
    assert counts[True] > 200 and counts[False] > 3 * counts[True]
    for x, y, inside in (
        (rect.left(), rect.top(), True),
        (rect.right(), rect.bottom(), True),
        (rect.left() - 1, rect.top(), False),
        (rect.left(), rect.top() - 1, False),
        (rect.right() + 1, rect.bottom(), False),
        (rect.right(), rect.bottom() + 1, False),
    ):
        m.click(QPoint(x, y))
        assert m.placed == [selected] * inside, (x, y, rect)
        m.placed.clear()


@pytest.mark.parametrize("scale", [0.85, 1.0, 1.5])
def test_a_click_on_the_compact_bar_starts_and_ends_on_the_word(mouse, scale):
    m = mouse("word", selected=2, scale=scale)
    panel, bar = m.panel, m.panel._bar
    word = bar.word.rect()
    places = {
        "word": m.on(bar.word),
        "start of the word": m.on(bar.word, word.topLeft() + QPoint(2, 2)),
        "end of the word": m.on(bar.word, word.bottomRight() - QPoint(2, 2)),
        "line below": m.on(bar.where),
        "score": m.on(bar.points),
        "dot": m.on(bar.dot),
        "top edge": QPoint(m.on(bar.word).x(), bar.y() + 2),
        "bottom edge": QPoint(m.on(bar.word).x(), bar.y() + bar.height() - 2),
        "above the bar": QPoint(m.on(bar.word).x(), bar.y() - 4),
    }
    for (down, at), (up, to) in product(places.items(), repeat=2):
        QTest.mousePress(panel, LEFT, pos=at)
        QTest.mouseRelease(panel, LEFT, pos=to)
        assert m.placed == [2] * ("word" in down and "word" in up), (down, up)
        m.placed.clear()
    QTest.mouseRelease(panel, LEFT, pos=places["word"])
    assert not m.placed, "a release without a press"

    # with the moves between that a real pointer makes: two points apart drag the panel
    for (down, at), (up, to) in product(places.items(), repeat=2):
        m.press(at)
        m.release(to)
        assert m.placed == [2] * ("word" in down and down == up), (down, up)
        m.placed.clear()
    top = m.on(bar.word, QPoint(word.center().x(), 0))
    for out, inside in ((QPoint(0, -1), QPoint(0, 0)), (QPoint(0, -1), QPoint(1, 0))):
        m.press(top + out)
        m.release(top + inside)
        m.press(top + inside)
        m.release(top + out)
        assert not m.placed, "one end is beside the word, too near for a drag"
    m.press(top)
    m.release(top + QPoint(1, 1))
    assert m.placed == [2]


WORDS = ["AX", "QI", "WORDA", "JUKEBOX", "COMPREHENSIVELY", "W" * 15]


@pytest.mark.parametrize("scale", [0.85, 1.0, 1.25, 1.5])
@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("settled", [True, False])
def test_the_room_beside_the_word_places_nothing(mouse, scale, word, settled):
    m = mouse("word", selected=1, scale=scale)
    for text in ("AX" if len(word) > 5 else "W" * 15, word):  # the word before, then this one
        moves = [dataclasses.replace(move, word=text) for move in m.moves]
        if settled:
            m.show(moves)
        else:
            m.panel.show_snapshot(snap(moves, len(moves), pid="a"), 1, 0.1)
    bar, label = m.panel._bar, m.panel._bar.word
    letters = QFontMetricsF(label.font()).horizontalAdvance(word)
    start = m.on(label, QPoint(0, 0))
    cell = m.on(bar, bar.center.geometry().bottomRight()).x()
    score = m.on(bar.points, QPoint(0, 0)).x()
    assert start.x() < cell < score
    assert start.x() + letters <= cell  # a long word is made smaller until it fits
    counts = {True: 0, False: 0}
    for y in (start.y(), start.y() + label.height() // 2, start.y() + label.height() - 1):
        for x in range(start.x() - 8, score + 1):
            m.click(QPoint(x, y))
            placed, m.placed[:] = list(m.placed), []
            if start.x() <= x <= min(start.x() + math.floor(letters) - 1, cell):
                assert placed == [1], (x, y, "on the letters")
            elif x < start.x() or x > min(start.x() + math.ceil(letters) + 1, cell):
                assert placed == [], (x, y, "beside the letters")
            counts[bool(placed)] += 1
    assert counts[True] >= 3 * math.floor(letters)
    assert counts[False] >= 3 * (score - start.x() - math.ceil(letters) - 2)
    assert score - start.x() - letters > 40 * scale or len(word) > 7
    assert label.width() <= math.ceil(letters) + 1, "the label is as wide as its letters"


@pytest.mark.parametrize("scale", [0.85, 1.0, 1.25, 1.5])
@pytest.mark.parametrize("settled", [True, False])
def test_a_short_word_after_a_long_one_has_its_full_size(mouse, scale, settled):
    m = mouse("word", selected=1, scale=scale)
    label = m.panel._bar.word
    full, sizes = label.font().pixelSize(), []
    for text in ("W" * 15, "AX", "COMPREHENSIVELY", "QI", "W" * 15, "W" * 15, "AX"):
        moves = [dataclasses.replace(move, word=text) for move in m.moves]
        if settled:
            m.show(moves)
        else:
            m.panel.show_snapshot(snap(moves, len(moves), pid="a"), 1, 0.1)
        sizes.append(label.font().pixelSize())
        place = label.geometry()
        QApplication.processEvents()
        assert label.geometry() == place, (text, "the label was at its place before the events")
    assert sizes[1] == sizes[3] == sizes[6] == full
    assert sizes[0] == sizes[4] == sizes[5] < sizes[2] <= full


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("other", [RIGHT, MIDDLE])
def test_only_the_left_button_alone_places(mouse, target, other):
    m = mouse(target, selected=1)
    at, index = m.on(target), m.index(target)
    m.click(at, other)
    assert not m.placed
    m.press(at)
    m.click(at, other)
    m.release(at)
    assert not m.placed, "another button went down and up while the left one was down"
    m.press(at, other)
    m.click(at)
    m.release(at, other)
    assert not m.placed, "the other button was down all the time"
    m.press(at)
    m.press(at, other)
    m.release(at)
    m.release(at, other)
    assert not m.placed, "the other button came up last"
    m.click(at)
    assert m.placed == [index]


def more_plays(m):
    m.moves = many(m.raw, 12)
    m.show()


CHANGES = {
    "another position": lambda m: m.show(m.moves[::-1], pid="b"),
    "the same plays of another position": lambda m: m.show(pid="b"),
    "other plays of this position": lambda m: m.show(m.moves[::-1]),
    "a new play above it": lambda m: m.show([m.moves[-1], *m.moves[:-1]]),
    "the selection on another page": lambda m: m.show(selected=(m.panel._selected + 3) % 6),
    "no plays": lambda m: m.panel.show_snapshot(Snapshot(Status.READING, "Reading"), 0),
    "a question in their place": lambda m: m.panel.show_snapshot(
        Snapshot(Status.CHECK, "2 squares to check"), 0
    ),
    "another position and back": lambda m: (m.show(m.moves[::-1], pid="b"), m.show()),
    "the other view and back": lambda m: [
        m.panel.set_compact(not m.panel.is_compact()) for _ in range(2)
    ],
}
CHANGES_OF_THE_CARDS = {
    "another page": lambda m: m.panel.pager.next.click(),
    "another page and back": lambda m: (m.panel.pager.next.click(), m.panel.pager.prev.click()),
    "all letters in their place": lambda m: m.panel.all_key.clicked.emit(),
    "all letters and back": lambda m: [m.panel.all_key.clicked.emit() for _ in range(2)],
}
NO_CHANGES = {
    "nothing": lambda m: None,
    "the same position again": lambda m: m.show(),
    "a note": lambda m: m.panel.set_note("Confirm rack tile 2"),
    "an older result": lambda m: m.panel.set_age(12.0),
    "more plays below": more_plays,
}
UNSURE = (("rack", 6, "O", ("O", "Q")),)


@pytest.mark.parametrize("page", [0, 1])
@pytest.mark.parametrize(
    "target, change",
    [*product(TARGETS, CHANGES), *product(TARGETS[:3], CHANGES_OF_THE_CARDS)],
)
def test_a_play_that_changes_under_the_button_is_not_placed(mouse, target, change, page):
    m = mouse(target, selected=3 * page, unsure=UNSURE)
    at = m.on(target)
    m.press(at)
    {**CHANGES, **CHANGES_OF_THE_CARDS}[change](m)
    m.release(at)
    assert not m.placed and not m.held
    m.show(pid="c")
    m.click(m.on(target))
    assert m.placed == [m.index(target)], "the next click counts"


@pytest.mark.parametrize("page", [0, 1])
@pytest.mark.parametrize("target, same", [*product(TARGETS, NO_CHANGES)])
def test_a_play_that_stays_under_the_button_is_placed(mouse, target, same, page):
    m = mouse(target, selected=3 * page)
    at, index = m.on(target), m.index(target)
    assert index == (3 * page if target == "word" else 3 * page + target)
    m.press(at)
    NO_CHANGES[same](m)
    m.release(at)
    assert m.placed == [index]


@pytest.mark.parametrize("card", [0, 1, 2])
@pytest.mark.parametrize("change", [*CHANGES, *CHANGES_OF_THE_CARDS, *NO_CHANGES])
def test_a_button_that_leaves_a_card_and_comes_back_places_what_it_went_down_on(
    mouse, card, change
):
    m = mouse(card, unsure=UNSURE)
    at, index = m.on(card), m.index(card)
    m.press(at)
    m.move(m.on(m.panel.title))
    {**CHANGES, **CHANGES_OF_THE_CARDS, **NO_CHANGES}[change](m)
    m.move(at)
    m.release(at)
    assert m.placed == [index] * (change in NO_CHANGES)


@pytest.mark.parametrize("card, page", [*product([0, 1, 2], [0, 1])])
def test_a_key_on_a_card_shows_and_holds_and_places_nothing(qapp, mouse, card, page):
    m = mouse(card, selected=3 * page)
    widget, index = m.panel.cards[card], 3 * page + card
    for key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
        QTest.keyClick(widget, key)
    widget.click()
    widget.animateClick()
    for _ in range(500):  # animateClick lets go after 100 ms
        if len(m.held) + len(m.placed) == 5:
            break
        QTest.qWait(10)
    assert not m.placed and m.held == [index] * 5


@pytest.mark.parametrize("target", TARGETS)
def test_both_halves_of_a_double_click_are_clicks_on_the_same_play(mouse, target):
    m = mouse(target, selected=1)
    QTest.mouseDClick(m.window, LEFT, NO_KEYS, m.on(target))
    assert m.placed == [m.index(target)] * 2


@pytest.mark.parametrize("card", [0, 1, 2])
def test_a_click_on_a_card_starts_and_ends_on_that_card(mouse, card):
    m = mouse(card, unsure=UNSURE)
    panel, cards = m.panel, m.panel.cards
    others = [
        panel.title,
        panel.pill,
        panel.subtitle,
        panel.pager.next,
        panel.pager.range,
        panel.pause_btn,
        panel.banner,
        panel.chip_btns[0],
        panel.none_key,
        panel.updated,
        *(c for c in cards if c is not cards[card]),
    ]
    for other in others:
        assert other.isVisible()
        m.press(m.on(other))
        m.release(m.on(card))
        m.press(m.on(card))
        m.release(m.on(other))
        assert not m.placed, other
        assert panel.pager.range.text() == "1 to 3" and panel.view.chips is not None
    QTest.mouseRelease(cards[card], LEFT)
    assert not m.placed, "a release that goes to a card without a press"
    edge = cards[card].rect().bottomRight()
    for at, to in product((QPoint(1, 1), edge - QPoint(1, 1)), repeat=2):
        m.press(m.on(card, at))
        m.release(m.on(card, to))
    assert m.placed == [card] * 4
    m.press(m.on(card))
    m.release(m.on(card, edge + QPoint(0, 2)))
    assert m.placed == [card] * 4


@pytest.mark.parametrize("card", [0, 1, 2])
def test_a_click_while_the_menu_is_open_places_nothing(qapp, mouse, card):
    m = mouse(card, selected=1)
    at = m.on(card, QPoint(20, 20))
    m.panel.more_btn.click()
    qapp.processEvents()
    menu = m.panel.menu
    assert menu.isVisible() and not menu.geometry().contains(m.panel.mapToGlobal(at))
    QTest.mouseClick(m.panel.cards[card], LEFT)
    assert not m.placed and menu.isVisible(), "a click that goes past the menu"
    m.click(at)
    assert not m.placed and not menu.isVisible(), "the click that closes the menu"
    m.click(at)
    assert m.placed == [m.index(card)]


@pytest.mark.parametrize("target", TARGETS)
def test_a_click_while_a_dialog_is_open_places_nothing(qapp, mouse, dialog, target):
    m = mouse(target, selected=1)
    at = m.on(target)
    m.click(at)
    assert not m.placed, "a click that the dialog keeps away"
    QTest.mouseClick(m.target(target), LEFT)
    assert not m.placed, "a click that goes past the dialog"
    dialog.close()
    qapp.processEvents()
    m.click(at)
    assert m.placed == [m.index(target)]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("opens", ["menu", "dialog"])
def test_a_menu_or_a_dialog_that_opens_under_the_button_places_nothing(qapp, mouse, target, opens):
    m = mouse(target, selected=1)
    at = m.on(target)
    over = m.panel.menu
    if opens == "dialog":
        over = QDialog()
        over.setModal(True)
    for release in (
        lambda: m.release(at),
        lambda: QTest.mouseRelease(m.panel, LEFT, pos=at),
        lambda: QTest.mouseRelease(m.target(target), LEFT),
    ):
        m.press(at)
        over.show()
        qapp.processEvents()
        release()
        over.hide()
        qapp.processEvents()
        m.release(at)
        assert not m.placed
    m.click(at)
    assert m.placed == [m.index(target)]


def lose_the_release(qapp, m, target, to):
    """The button goes down on a play, and the panel never gets the release."""
    if to == "nowhere":
        if target == "word":
            QTest.mousePress(m.panel, LEFT, pos=m.on(target))
        else:
            QTest.mousePress(m.target(target), LEFT)
        return
    over = m.panel.menu
    if to == "a dialog":
        over = QDialog()
        over.setModal(True)
    m.press(m.on(target))
    over.show()
    qapp.processEvents()
    m.release(m.on(target))
    over.hide()
    qapp.processEvents()


def other_widgets(m, target):
    """Where the button can go down beside the play: the controls first, then what is no control."""
    panel, bar = m.panel, m.panel._bar
    if target == "word":
        return [bar.next, bar.prev, bar.expand, bar.where, bar.points, bar.dot]
    rest = [card for card in panel.cards if card is not panel.cards[target]]
    return [panel.pager.next, panel.pause_btn, panel.more_btn, *rest, panel.title, panel.updated]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("to", ["a dialog", "the menu", "nowhere"])
@pytest.mark.parametrize("looks", [0, 3])
@pytest.mark.parametrize("button", [LEFT, RIGHT])
def test_a_release_that_the_panel_does_not_get_ends_the_click(
    qapp, mouse, target, to, looks, button
):
    m = mouse(target, selected=1)
    at, index, widget = m.on(target), m.index(target), m.target(target)
    releases = (
        lambda: m.release(at),
        lambda: QTest.mouseRelease(m.panel, LEFT, pos=at),
        lambda: QTest.mouseRelease(widget, LEFT),
    )
    for other in other_widgets(m, target):
        assert other.isVisible()
        m.press(m.on(other))
        m.release(at)
        assert not m.placed and not m.held, "without a release that went astray"
        for release in releases:
            for direct in (False, True):
                lose_the_release(qapp, m, target, to)
                assert not m.placed
                for _ in range(looks):  # the same position again, and the result gets older
                    m.show()
                    m.panel.set_age(3.0)
                if direct:
                    QTest.mousePress(other, button)
                else:
                    m.press(m.on(other), button)
                release()
                m.release(at, button)
                assert not m.placed, (other, "the button went down beside the play")
                assert not m.held and m.panel.is_compact() == (target == "word")
                m.panel.menu.hide()
                m.panel.set_compact(target == "word")
                m.show(selected=1)
                assert m.index(target) == index and m.on(target) == at
    m.click(at)
    assert m.placed == [index]


@pytest.mark.parametrize("target", TARGETS)
def test_a_panel_that_goes_out_of_view_under_the_button_places_nothing(qapp, mouse, target):
    m = mouse(target, selected=1)
    at = m.on(target)
    for release in (
        lambda: m.release(at),
        lambda: QTest.mouseRelease(m.panel, LEFT, pos=at),
        lambda: QTest.mouseRelease(m.target(target), LEFT),
    ):
        m.press(at)
        m.panel.hide()
        qapp.processEvents()
        m.panel.show()
        qapp.processEvents()
        release()
        assert not m.placed
    m.click(at)
    assert m.placed == [m.index(target)]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "by, placed",
    [
        ((0, 0), True),
        ((2, 1), True),
        ((-3, 2), True),
        ((0, 120), False),
        ((0, -120), False),
        ((400, 0), False),
        ((-40, 90), False),
        ((150, 0), False),
    ],
)
def test_a_panel_that_moves_under_the_button_places_only_what_stays_under_it(
    qapp, mouse, target, by, placed
):
    m = mouse(target, selected=1)
    widget = m.target(target)
    at, index = m.on(target, QPoint(20, widget.height() // 2)), m.index(target)
    m.press(at)
    m.panel.move(m.panel.pos() + QPoint(*by))
    qapp.processEvents()
    m.release(at - QPoint(*by))
    assert m.placed == [index] * placed


@pytest.mark.parametrize("target", ["word", 0, 1, 2])
@pytest.mark.parametrize("opens", ["menu", "dialog", "keyboard", "context"])
def test_a_popup_that_closed_before_release_cancels_the_click(qapp, mouse, target, opens):
    from PySide6.QtGui import QKeySequence, QShortcut
    from PySide6.QtWidgets import QMenu

    m = mouse(target, selected=1)
    at = m.on(target)
    over = m.panel.menu
    if opens == "dialog":
        over = QDialog()
        over.setModal(True)
    elif opens == "context":
        over = QMenu(m.panel)
        over.addAction("Context")
    elif opens == "keyboard":
        shortcut = QShortcut(QKeySequence("F8"), m.panel)
        shortcut.activated.connect(over.show)
    m.press(at)
    if opens == "keyboard":
        QTest.keyClick(m.panel, Qt.Key.Key_F8)
    else:
        over.show()
    qapp.processEvents()
    assert over.isVisible()
    over.hide()
    qapp.processEvents()
    m.release(at)
    assert not m.placed
    m.click(at)
    assert m.placed == [m.index(target)]
