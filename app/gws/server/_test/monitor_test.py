import sys

import pytest

import gws
import gws.lib.watcher
import gws.server.monitor as monitor


class _FailingObject:
    def periodic_task(self):
        raise ValueError('failed')


def test_failed_periodic_task_updates_last_time():
    t = monitor._Task(obj=_FailingObject(), frequency=30, lastTime=0)
    monitor.Object._run_periodic_tasks(None, [t])
    assert t.lastTime > 0


class _Uwsgi:
    def __init__(self):
        self.signals = []
        self.timers = []

    def register_signal(self, *args):
        self.signals.append(args)

    def add_timer(self, *args):
        self.timers.append(args)


class _Watcher:
    def __init__(self, notify):
        self.notify = notify
        self.dirs = []
        self.files = []
        self.startCount = 0

    def add_directory(self, *args):
        self.dirs.append(args)

    def add_file(self, path):
        self.files.append(path)

    def start(self):
        self.startCount += 1


@pytest.fixture
def env(monkeypatch, tmp_path):
    e = gws.Data(uwsgi=_Uwsgi(), watchers=[])

    def new(notify):
        w = _Watcher(notify)
        e.watchers.append(w)
        return w

    monkeypatch.setitem(sys.modules, 'uwsgi', e.uwsgi)
    monkeypatch.setattr(gws.lib.watcher, 'new', new)
    monkeypatch.setattr(monitor, '_LOCK_FILE', str(tmp_path / 'lock'))
    monkeypatch.setattr(monitor, '_RELOAD_FILE', str(tmp_path / 'reload'))
    monkeypatch.setattr(monitor, '_RECONFIGURE_FILE', str(tmp_path / 'reconfigure'))
    return e


def _monitor(withWatch=True):
    m = monitor.Object()
    m.config = gws.Config(withWatch=withWatch)
    m.configure()
    return m


def test_start_only_starts_timer(env):
    m = _monitor()
    m.start()
    assert env.uwsgi.signals == [(42, 'worker2', m._tick)]
    assert env.uwsgi.timers == [(42, monitor._TICK_FREQUENCY)]
    assert env.watchers == []


def test_first_tick_starts_watcher_once(env):
    m = _monitor()
    m.watch_directory('dir_1', 'pattern_1', recursive=True)
    m.watch_file('file_1')
    m.start()
    m._tick(42)
    m._tick(42)
    assert len(env.watchers) == 1
    assert env.watchers[0].dirs == [('dir_1', 'pattern_1', True)]
    assert env.watchers[0].files == ['file_1']
    assert env.watchers[0].startCount == 1


def test_without_watch(env):
    m = _monitor(withWatch=False)
    m.start()
    m._tick(42)
    assert env.watchers == []


def test_watcher_event_reconfigures_once(env, monkeypatch):
    m = _monitor()
    calls = []
    monkeypatch.setattr(m, '_reload', calls.append)
    m.start()
    m._tick(42)
    assert calls == []
    env.watchers[0].notify('modified', 'file_1')
    m._tick(42)
    m._tick(42)
    assert calls == [True]
