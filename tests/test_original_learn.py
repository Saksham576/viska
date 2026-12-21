"""The "copy what I said" and "learn from selected text" actions, end to end."""

import json
import uuid
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication

from viska.cli import _DBUS_METHODS, build_parser, picked_verb
from viska.core.hotkeys.base import BackendStatus, HotkeyBackend
from viska.core.hotkeys.manager import HotkeyManager
from viska.core.hotkeys.portal import LEARN_ID, ORIGINAL_ID, PortalHotkeyBackend
from viska.core.hotkeys.windows import WindowsHotkeyBackend, parse_windows_combo
from viska.core.hotkeys.x11 import X11HotkeyBackend
from viska.core.ipc import SingleInstance
from viska.core.settings import SettingsService
from viska.core.state import AppController
from viska.dbusapi import ViskaDBusService
from viska.tray import TrayIcon

ACTIONS = [
    ("original", "hotkeyOriginal", "originalRequested"),
    ("learn", "hotkeyLearn", "learnRequested"),
]


@pytest.mark.parametrize(("_verb", "prop", "_signal"), ACTIONS)
def test_settings_round_trip(qapp, tmp_path, _verb, prop, _signal) -> None:
    path = tmp_path / "config.json"
    settings = SettingsService(path)
    assert getattr(settings, prop) == ""
    changed: list[str] = []
    getattr(settings, f"{prop}Changed").connect(changed.append)
    setattr(settings, prop, " ctrl+alt+shift+o ")
    assert changed == ["ctrl+alt+shift+o"]
    assert getattr(SettingsService(path), prop) == "ctrl+alt+shift+o"
    setattr(settings, prop, " ")
    assert getattr(SettingsService(path), prop) == ""


def test_saved_shortcuts_are_stripped(qapp, tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"schema_version": 27, "hotkey_original": " f9 ",
                                "hotkey_learn": " f10 "}))
    settings = SettingsService(path)
    assert (settings.hotkeyOriginal, settings.hotkeyLearn) == ("f9", "f10")


OPTIONAL = ["hotkeyCommand", "hotkeyOriginal", "hotkeyLearn"]
OTHERS = ["hotkeyToggle", "hotkeyToggleAlt", "hotkeyTranslate", "hotkeyPtt", "hotkeyLanguage"]


@pytest.mark.parametrize("first", OPTIONAL)
@pytest.mark.parametrize("second", OPTIONAL + OTHERS)
def test_optional_shortcuts_never_duplicate(qapp, tmp_path, first, second) -> None:
    if first == second:
        return
    settings = SettingsService(tmp_path / "config.json")
    setattr(settings, first, "ctrl+alt+shift+r")
    before = getattr(settings, second)
    setattr(settings, second, "alt+ctrl+shift+r")  # same chord, other spelling
    assert getattr(settings, second) == before
    assert getattr(settings, first) == "ctrl+alt+shift+r"


@pytest.mark.parametrize("prop", ["hotkeyOriginal", "hotkeyLearn"])
@pytest.mark.parametrize("other", OTHERS[:2] + OTHERS[3:])
def test_new_shortcut_cannot_take_a_bound_one(qapp, tmp_path, prop, other) -> None:
    settings = SettingsService(tmp_path / "config.json")
    setattr(settings, prop, getattr(settings, other))
    assert getattr(settings, prop) == ""


@pytest.mark.parametrize(("_verb", "_prop", "signal"), ACTIONS)
def test_manager_forwards_except_while_muted(qapp, tmp_path, _verb, _prop, signal) -> None:
    backend = HotkeyBackend()
    manager = HotkeyManager(SettingsService(tmp_path / "config.json"), backends=[backend])
    seen: list[bool] = []
    getattr(manager, signal).connect(lambda: seen.append(True))
    getattr(backend, signal).emit()
    manager.set_muted(True)
    getattr(backend, signal).emit()
    assert seen == [True]


@pytest.mark.parametrize("platform", ["darwin", "win32", "linux"])
def test_manager_passes_shortcuts_to_backends(qapp, tmp_path, monkeypatch, platform) -> None:
    import viska.core.hotkeys.manager as manager_mod

    settings = SettingsService(tmp_path / "config.json")
    settings.hotkeyOriginal = "ctrl+alt+shift+o"
    settings.hotkeyLearn = "ctrl+alt+shift+k"
    monkeypatch.setattr(manager_mod, "sys", SimpleNamespace(platform=platform))
    backends = {backend.id: backend for backend in HotkeyManager(settings).backends}
    if platform == "darwin":
        backend = backends["macos"]
        assert (backend._original_combo, backend._learn_combo) == (
            "ctrl+alt+shift+o", "ctrl+alt+shift+k")
    elif platform == "win32":
        backend = backends["windows"]
        assert backend._combos["original"] == "ctrl+alt+shift+o"
        assert backend._combos["learn"] == "ctrl+alt+shift+k"
    else:
        portal, x11 = backends["portal"], backends["x11"]
        assert (portal._original_trigger, portal._learn_trigger) == (
            "CTRL+ALT+SHIFT+o", "CTRL+ALT+SHIFT+k")
        assert x11._original == (frozenset({"ctrl", "alt", "shift"}), "o")
        assert x11._learn == (frozenset({"ctrl", "alt", "shift"}), "k")


def test_portal_shortcuts_are_optional(qapp, monkeypatch, qtbot) -> None:
    entries: list[list] = []
    monkeypatch.setattr(PortalHotkeyBackend, "probe", lambda self: BackendStatus("ready"))
    monkeypatch.setattr(PortalHotkeyBackend, "_run",
                        lambda self, generation, stop, value: entries.append(value))
    empty = PortalHotkeyBackend()
    assert empty.start()
    empty.stop()
    assert not {ORIGINAL_ID, LEARN_ID} & {item[0] for item in entries[-1]}
    configured = PortalHotkeyBackend(original_trigger="CTRL+ALT+o", learn_trigger="CTRL+ALT+k")
    assert configured.start()
    triggers = {item[0]: item[1]["preferred_trigger"] for item in entries[-1]}
    assert triggers[ORIGINAL_ID] == ("s", "CTRL+ALT+o")
    assert triggers[LEARN_ID] == ("s", "CTRL+ALT+k")
    configured._session_handle = "session"
    configured._set_status(BackendStatus("ready"))
    for identifier, signal in ((ORIGINAL_ID, configured.originalRequested),
                               (LEARN_ID, configured.learnRequested)):
        with qtbot.waitSignal(signal):
            configured._deliver((configured._generation, "Activated", identifier))
    configured.stop()


def test_windows_shortcuts_are_optional(qapp, monkeypatch) -> None:
    from test_windows_hotkeys import _FakeKernel32, _FakeUser32

    import viska.core.hotkeys.windows as windows

    user32 = _FakeUser32()
    monkeypatch.setattr(windows, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(windows, "_user32", lambda: user32)
    monkeypatch.setattr(windows, "_kernel32", lambda: _FakeKernel32())
    backend = WindowsHotkeyBackend()
    assert backend.start()
    assert not {0x564E, 0x564F} & set(user32.registered)
    assert "original" not in backend.status.detail and "learn" not in backend.status.detail
    backend.stop()

    configured = WindowsHotkeyBackend(original_combo="ctrl+alt+o", learn_combo="ctrl+alt+k")
    seen: list[str] = []
    configured.originalRequested.connect(lambda: seen.append("original"))
    configured.learnRequested.connect(lambda: seen.append("learn"))
    user32.queue_hotkey(0x564E, *parse_windows_combo("ctrl+alt+o"))
    user32.queue_hotkey(0x564F, *parse_windows_combo("ctrl+alt+k"))
    assert configured.start()
    assert {0x564E, 0x564F} <= set(user32.registered)
    configured.stop()
    QCoreApplication.processEvents()
    assert seen == ["original", "learn"]


def test_windows_rejects_unsupported_shortcut(qapp, monkeypatch) -> None:
    import viska.core.hotkeys.windows as windows

    monkeypatch.setattr(windows, "sys", SimpleNamespace(platform="win32"))
    status = WindowsHotkeyBackend(original_combo="o", learn_combo="k").probe()
    assert not status.usable
    assert "original=o" in status.detail and "learn=k" in status.detail


def test_macos_shortcuts_emit_once_per_press(qapp) -> None:
    from viska.core.hotkeys.macos import _EVENT_KEY_DOWN, _EVENT_KEY_UP, MacOSHotkeyBackend

    backend = MacOSHotkeyBackend(original_combo="cmd+alt+o", learn_combo="cmd+alt+k")
    seen: list[str] = []
    backend.originalRequested.connect(lambda: seen.append("original"))
    backend.learnRequested.connect(lambda: seen.append("learn"))
    flags = 0x100000 | 0x80000
    for keycode in (31, 40):  # o, k
        backend._handle_key_event(_EVENT_KEY_DOWN, keycode, flags, 1.0)
        backend._handle_key_event(_EVENT_KEY_DOWN, keycode, flags, 1.1)  # autorepeat
        backend._handle_key_event(_EVENT_KEY_UP, keycode, flags, 1.2)
    assert seen == ["original", "learn"]


@pytest.mark.parametrize("field", ["original_combo", "learn_combo"])
def test_macos_rejects_unsupported_shortcut(qapp, monkeypatch, field) -> None:
    import viska.core.hotkeys.macos as macos

    monkeypatch.setattr(macos, "sys", SimpleNamespace(platform="darwin"))
    status = macos.MacOSHotkeyBackend(**{field: "nonsense"}).probe()
    assert not status.usable
    assert field.split("_")[0] in status.detail


def test_x11_shortcuts_emit_once_per_press(qapp, monkeypatch) -> None:
    backend = X11HotkeyBackend(original_combo="ctrl+alt+o", learn_combo="ctrl+alt+k")
    monkeypatch.setattr(backend, "_key_name", lambda key: key)
    seen: list[str] = []
    backend.originalRequested.connect(lambda: seen.append("original"))
    backend.learnRequested.connect(lambda: seen.append("learn"))
    backend._on_press("ctrl")
    backend._on_press("alt")
    for key in ("o", "k"):
        backend._on_press(key)
        backend._on_press(key)  # autorepeat
        backend._on_release(key)
    backend._on_press("o")
    assert seen == ["original", "learn", "original"]


@pytest.mark.parametrize(("verb", "_prop", "_signal"), ACTIONS)
def test_cli_verb_and_dbus_method(qapp, verb, _prop, _signal) -> None:
    assert picked_verb(build_parser().parse_args([f"--{verb}"])) == verb
    method = _DBUS_METHODS[verb]
    seen: list[str] = []
    dbus = ViskaDBusService(
        AppController(),
        show_original=lambda: seen.append("original"),
        learn_from_selection=lambda: seen.append("learn"),
    )
    getattr(dbus, method)()
    assert seen == [verb]
    getattr(ViskaDBusService(AppController()), method)()  # without a callback: no-op


def test_cli_help_texts() -> None:
    text = " ".join(build_parser().format_help().split())
    assert "copy the latest dictation as it was before proofreading" in text
    assert "learn names from the text you have selected and corrected" in text


@pytest.mark.parametrize("verb", ["original", "learn"])
def test_verb_reaches_the_running_instance(qapp, qtbot, verb) -> None:
    import sys

    if sys.platform == "win32":
        pytest.skip("same-thread QLocalServer blocks Windows named-pipe acceptance")
    name = f"viska-test-{uuid.uuid4().hex}"
    primary = SingleInstance(name)
    try:
        assert primary.acquire()
        with qtbot.waitSignal(primary.verbReceived, timeout=2000) as blocker:
            assert SingleInstance(name).send(verb)
        assert blocker.args == [verb]
    finally:
        primary.release()


def test_tray_actions_appear_once_connected(qapp) -> None:
    tray = TrayIcon(AppController())
    assert not tray._original_action.isVisible()
    assert not tray._learn_action.isVisible()
    seen: list[str] = []
    tray.originalRequested.connect(lambda: seen.append("original"))
    assert tray._original_action.isVisible()
    assert not tray._learn_action.isVisible()
    tray.learnRequested.connect(lambda: seen.append("learn"))
    assert tray._learn_action.isVisible()
    assert tray._original_action.text() == "Copy what I said"
    assert tray._learn_action.text() == "Learn from selected text…"
    tray._original_action.trigger()
    tray._learn_action.trigger()
    assert seen == ["original", "learn"]
    menu = tray.contextMenu().actions()
    command = menu.index(tray._command_action)
    assert menu[command + 1:command + 3] == [tray._original_action, tray._learn_action]


@pytest.fixture
def shell(qapp, tmp_path):
    from test_app_shell import make_shell

    shell = make_shell(qapp, tmp_path)
    yield shell
    shell.shutdown()


@pytest.mark.parametrize(("restored", "message"), [
    (True, "The text from before proofreading is on the clipboard."),
    (False, "There is no earlier version of the latest dictation."),
])
def test_app_shows_original_without_taking_focus(shell, monkeypatch, restored, message) -> None:
    notes: list[tuple[str, str]] = []
    focused: list[bool] = []
    monkeypatch.setattr(shell, "_notify", lambda title, body: notes.append((title, body)))
    monkeypatch.setattr(shell, "focusWindow", lambda: focused.append(True))
    monkeypatch.setattr(shell.finalization, "restoreOriginal", lambda: restored)
    shell.handleVerb("original")
    shell.hotkeys.originalRequested.emit()
    assert notes == [("What you said", message)] * 2
    assert focused == []


def test_app_learns_through_the_learning_service(shell) -> None:
    shell.__dict__.pop("learning", None)
    shell.learnFromSelection()  # no learning service: nothing happens
    seen: list[bool] = []
    shell.learning = SimpleNamespace(learnFromSelection=lambda: seen.append(True))
    shell.handleVerb("learn")
    shell.hotkeys.learnRequested.emit()
    assert seen == [True, True]
    del shell.learning


@pytest.mark.parametrize("prop", ["hotkeyOriginal", "hotkeyLearn"])
def test_app_restarts_hotkeys_on_change(shell, monkeypatch, prop) -> None:
    restarts: list[bool] = []
    monkeypatch.setattr(shell.hotkeys, "restart", lambda: restarts.append(True))
    setattr(shell.settings, prop, "ctrl+alt+shift+o")
    assert restarts == [True]


def test_app_connects_the_tray_and_dbus(qapp, tmp_path, monkeypatch) -> None:
    import sys

    import viska.app as app_mod

    monkeypatch.setattr(app_mod, "QSystemTrayIcon",
                        SimpleNamespace(isSystemTrayAvailable=lambda: True))
    monkeypatch.setattr(app_mod.ViskaShell, "showOriginal",
                        lambda self: seen.append("original"))
    monkeypatch.setattr(app_mod.ViskaShell, "learnFromSelection",
                        lambda self: seen.append("learn"))
    seen: list[str] = []
    settings = SettingsService(tmp_path / "config.json")
    settings.language = "en"
    settings.hotkeysEnabled = False
    settings.soundCues = False
    shell = app_mod.ViskaShell(qapp, settings=settings)
    try:
        assert shell.tray is not None
        assert shell.tray._original_action.isVisible()
        assert shell.tray._learn_action.isVisible()
        shell.tray._original_action.trigger()
        shell.tray._learn_action.trigger()
        if sys.platform != "win32":
            shell.dbus.Original()
            shell.dbus.Learn()
            assert seen == ["original", "learn"] * 2
        else:
            assert seen == ["original", "learn"]
    finally:
        shell.shutdown()
