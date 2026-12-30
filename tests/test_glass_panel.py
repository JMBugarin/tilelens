import dataclasses
import os
import string
from itertools import pairwise

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRect, Qt  # noqa: E402
from PySide6.QtGui import QFontMetricsF  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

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
    panel.cards[2].click()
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
    panel.cards[1].click()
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
