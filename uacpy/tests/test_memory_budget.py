"""models/_budget.py: one memory policy for every engine's estimate —
over half the free memory announced, over all of it
refused, an unreadable host announced above 2 GiB and never refused — and
the memory-backed test a work directory's files go through."""
import tempfile
from pathlib import Path

import pytest

from uacpy.core.exceptions import ConfigurationError
from uacpy.models import _budget
from uacpy.models._budget import (
    HEADROOM_FRACTION, UNREADABLE_HOST_BYTES, filesystem_type, memory_budget,
    work_dir_is_memory_backed,
)
from uacpy.models._workspace import FileManager, ScratchPolicy


def _weigh(monkeypatch, free, n_bytes):
    monkeypatch.setattr(_budget, 'available_memory_bytes', lambda: free)
    return memory_budget(n_bytes, model_name='Engine', what='table',
                         detail='The table is big.', remediation='Shrink it.')


class TestTheBudgetWeighsAgainstTheFreeMemory:

    FREE = 8 * 1024 ** 3

    def test_the_thresholds_are_half_the_free_memory_and_2_gib(
            self, monkeypatch):
        """The thresholds in literal bytes: 4 GiB of 8 GiB free is
        silent and one byte more is announced; 2 GiB on an unreadable host
        is silent and one byte more is announced."""
        assert _weigh(monkeypatch, self.FREE, 4 * 1024 ** 3) is None
        assert _weigh(monkeypatch, self.FREE, 4 * 1024 ** 3 + 1) is not None
        assert _weigh(monkeypatch, None, 2 * 1024 ** 3) is None
        assert _weigh(monkeypatch, None, 2 * 1024 ** 3 + 1) is not None

    def test_half_the_free_memory_is_silent(self, monkeypatch):
        assert _weigh(monkeypatch, self.FREE,
                      int(HEADROOM_FRACTION * self.FREE)) is None

    def test_one_byte_over_half_is_announced(self, monkeypatch):
        notice = _weigh(monkeypatch, self.FREE,
                        int(HEADROOM_FRACTION * self.FREE) + 1)
        assert 'over half' in notice.note
        assert notice.message.startswith('Engine: The table is big.')
        assert 'headroom' in notice.message
        assert notice.message.endswith('Shrink it.')

    def test_all_of_the_free_memory_is_announced_not_refused(
            self, monkeypatch):
        assert _weigh(monkeypatch, self.FREE, self.FREE) is not None

    def test_one_byte_over_the_free_memory_is_refused(self, monkeypatch):
        with pytest.raises(ConfigurationError,
                           match='more than the 8.0 GiB') as exc:
            _weigh(monkeypatch, self.FREE, self.FREE + 1)
        assert exc.value.code == 'memory.exceeds_free'
        assert 'The table is big.' in str(exc.value)
        assert exc.value.remediation == 'Shrink it.'


    def test_an_upper_bound_over_the_free_memory_is_announced(
            self, monkeypatch):
        monkeypatch.setattr(_budget, 'available_memory_bytes',
                            lambda: self.FREE)
        notice = memory_budget(self.FREE + 1, model_name='Engine',
                               what='file', detail='The file is big.',
                               remediation='Shrink it.', upper_bound=True)
        assert 'up to' in notice.note and 'not refused' in notice.message
        assert memory_budget(
            int(HEADROOM_FRACTION * self.FREE), model_name='Engine',
            what='file', detail='d', remediation='r', upper_bound=True) is None


class TestAnUnreadableHostIsAnnouncedNeverRefused:

    def test_the_cap_itself_is_silent(self, monkeypatch):
        assert _weigh(monkeypatch, None, UNREADABLE_HOST_BYTES) is None

    def test_one_byte_over_the_cap_is_announced(self, monkeypatch):
        notice = _weigh(monkeypatch, None, UNREADABLE_HOST_BYTES + 1)
        assert 'cannot be read' in notice.message
        assert 'not refused' in notice.message
        assert notice.message.endswith('Shrink it.')

    def test_any_size_is_announced_not_refused(self, monkeypatch):
        assert _weigh(monkeypatch, None,
                      1000 * UNREADABLE_HOST_BYTES) is not None


class TestTheFilesystemIsReadFromTheMountTable:

    @staticmethod
    def _table(tmp_path, rows):
        path = tmp_path / 'mounts'
        path.write_text(''.join(f'{dev} {mnt} {kind} rw 0 0\n'
                                for dev, mnt, kind in rows))
        return path

    def test_the_longest_mount_point_decides(self, tmp_path):
        table = self._table(tmp_path, [('/dev/sda1', '/', 'ext4'),
                                       ('tmpfs', '/uacpy_no_dir', 'tmpfs')])
        assert filesystem_type('/uacpy_no_dir/x/a.mod',
                               mount_table=table) == 'tmpfs'
        assert filesystem_type('/uacpy_no_dirx/a.mod',
                               mount_table=table) == 'ext4'

    def test_of_two_mounts_on_one_point_the_later_is_in_effect(
            self, tmp_path):
        table = self._table(tmp_path, [('/dev/sda1', '/', 'ext4'),
                                       ('/dev/sdb1', '/uacpy_no_dir', 'ext4'),
                                       ('tmpfs', '/uacpy_no_dir', 'tmpfs')])
        assert filesystem_type('/uacpy_no_dir/run',
                               mount_table=table) == 'tmpfs'

    def test_an_escaped_space_in_a_mount_point_is_decoded(self, tmp_path):
        table = self._table(tmp_path, [('/dev/sda1', '/', 'ext4'),
                                       ('tmpfs', r'/uacpy_no\040dir',
                                        'tmpfs')])
        assert filesystem_type('/uacpy_no dir/run',
                               mount_table=table) == 'tmpfs'

    def test_an_unreadable_table_answers_none(self, tmp_path):
        assert filesystem_type('/', mount_table=tmp_path / 'none') is None


class TestTheWorkDirectoryIsTheOneTheRunWritesInto:

    @staticmethod
    def _seen(monkeypatch, kind='ext4'):
        seen = []

        def fake(path, **kwargs):
            seen.append(Path(path))
            return kind
        monkeypatch.setattr(_budget, 'filesystem_type', fake)
        return seen

    def test_a_pinned_work_dir_is_weighed(self, monkeypatch, tmp_path):
        # Not tmp_path itself: the suite points the system temp directory
        # there, which would hide which of the two was weighed.
        seen = self._seen(monkeypatch, 'tmpfs')
        assert work_dir_is_memory_backed(
            ScratchPolicy(pinned_dir=tmp_path / 'wd', keeps_files=True,
                          on_tmpfs=False))
        assert seen == [tmp_path / 'wd']
        assert Path(tempfile.gettempdir()) != tmp_path / 'wd'

    def test_use_tmpfs_weighs_the_tmpfs_root(self, monkeypatch):
        seen = self._seen(monkeypatch)
        monkeypatch.setattr(FileManager, 'dev_shm_usable',
                            classmethod(lambda cls: True))
        assert not work_dir_is_memory_backed(
            ScratchPolicy(pinned_dir=None, keeps_files=False, on_tmpfs=True))
        assert seen == [FileManager.DEV_SHM_ROOT]

    def test_otherwise_the_system_temp_directory_is_weighed(
            self, monkeypatch):
        seen = self._seen(monkeypatch)
        work_dir_is_memory_backed(
            ScratchPolicy(pinned_dir=None, keeps_files=False,
                          on_tmpfs=False))
        assert seen == [Path(tempfile.gettempdir())]

    @pytest.mark.parametrize('kind, backed', [('tmpfs', True),
                                              ('ramfs', True),
                                              ('ext4', False),
                                              (None, False)])
    def test_only_tmpfs_and_ramfs_are_memory(self, monkeypatch, tmp_path,
                                              kind, backed):
        self._seen(monkeypatch, kind)
        assert work_dir_is_memory_backed(
            ScratchPolicy(pinned_dir=tmp_path, keeps_files=True,
                          on_tmpfs=False)) is backed


class TestTheHostHasOneAvailableMemoryReader:
    """``uacpy.core._host_memory.available_memory_bytes`` is the one reader
    the memory budget (``models/_budget.py``) weighs every engine's estimate
    against: MemAvailable first (in bytes),
    the sysconf pair without ``/proc/meminfo``, and ``None`` — not a negative
    size — when sysconf reports -1."""

    @staticmethod
    def _procfs(monkeypatch, text=None, pages=10):
        import builtins
        import io
        import os
        real_open = builtins.open

        def fake_open(path, *args, **kwargs):
            if path == '/proc/meminfo':
                if text is None:
                    raise OSError('no procfs')
                return io.StringIO(text)
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(builtins, 'open', fake_open)
        monkeypatch.setattr(os, 'sysconf', lambda name: (
            pages if name == 'SC_AVPHYS_PAGES' else 4096))
        from uacpy.core import _host_memory
        monkeypatch.setattr(_host_memory, '_cgroup_memory_headroom',
                            lambda: None)

    def test_memavailable_is_read_in_bytes(self, monkeypatch):
        from uacpy.core._host_memory import available_memory_bytes
        self._procfs(monkeypatch, "MemTotal:  100 kB\nMemFree:  1 kB\n"
                                  "MemAvailable:  12345 kB\n")
        assert available_memory_bytes() == 12345 * 1024

    def test_without_the_file_the_sysconf_pair_is_used(self, monkeypatch):
        from uacpy.core._host_memory import available_memory_bytes
        self._procfs(monkeypatch, None, pages=10)
        assert available_memory_bytes() == 40960

    def test_an_unknown_page_count_is_none(self, monkeypatch):
        from uacpy.core._host_memory import available_memory_bytes
        self._procfs(monkeypatch, None, pages=-1)
        assert available_memory_bytes() is None

    def test_on_macos_the_free_and_inactive_pages_are_counted(
            self, monkeypatch):
        import subprocess
        from uacpy.core._host_memory import available_memory_bytes
        self._procfs(monkeypatch, None, pages=-1)
        monkeypatch.setattr(subprocess, 'run', lambda *a, **k: (
            subprocess.CompletedProcess(a, 0, stdout=(
                'Mach Virtual Memory Statistics: (page size of 16384 bytes)\n'
                'Pages free:                                1000.\n'
                'Pages active:                            500000.\n'
                'Pages inactive:                           20000.\n'
                'Pages speculative:                          300.\n'
                'Pages wired down:                         70000.\n'
                '"Translation faults":                 123456789.\n'))))
        assert available_memory_bytes() == 21300 * 16384

    @staticmethod
    def _cgroup(tmp_path, lines, files):
        """A fake ``/proc/self/cgroup`` + cgroup tree under ``tmp_path``."""
        proc = tmp_path / 'cgroup'
        proc.write_text('\n'.join(lines) + '\n')
        root = tmp_path / 'fs'
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return str(proc), str(root)

    def test_a_v2_cgroup_limit_caps_the_host_figure(self, tmp_path,
                                                    monkeypatch):
        """Inside a container the host's MemAvailable
        overstates what the job may allocate; the cgroup's
        ``memory.max - memory.current`` wins when it is smaller, and a
        parent's limit binds the child."""
        from uacpy.core import _host_memory
        proc, root = self._cgroup(tmp_path, ['0::/job/step'], {
            'job/memory.max': '1000000', 'job/memory.current': '400000',
            'job/step/memory.max': 'max', 'job/step/memory.current': '300000',
        })
        assert _host_memory._cgroup_memory_headroom(proc, root) == 600000
        monkeypatch.setattr(_host_memory, '_cgroup_memory_headroom',
                            lambda: 600000)
        monkeypatch.setattr(_host_memory, '_host_available_memory_bytes',
                            lambda: 10 ** 12)
        assert _host_memory.available_memory_bytes() == 600000

    def test_the_inactive_page_cache_counts_as_headroom(self, tmp_path):
        """A cgroup's usage includes the page cache the kernel reclaims for
        a new allocation: its inactive file list (``memory.stat``) is
        headroom, as ``MemAvailable`` counts it on the host; the active
        list stays counted as used."""
        from uacpy.core import _host_memory
        proc, root = self._cgroup(tmp_path, ['0::/job'], {
            'job/memory.max': '1000000', 'job/memory.current': '900000',
            'job/memory.stat': 'anon 200000\nfile 700000\n'
                               'active_file 300000\ninactive_file 400000\n'})
        assert _host_memory._cgroup_memory_headroom(proc, root) == 500000
        proc, root = self._cgroup(tmp_path, ['3:memory:/job'], {
            'memory/job/memory.limit_in_bytes': '2048',
            'memory/job/memory.usage_in_bytes': '1848',
            'memory/job/memory.stat': 'cache 1500\ninactive_file 1\n'
                                      'total_inactive_file 1000\n'})
        assert _host_memory._cgroup_memory_headroom(proc, root) == 1200

    def test_an_unlimited_or_absent_cgroup_leaves_the_host_figure(self,
                                                                 tmp_path):
        from uacpy.core import _host_memory
        proc, root = self._cgroup(tmp_path, ['0::/job'], {
            'job/memory.max': 'max', 'job/memory.current': '5'})
        assert _host_memory._cgroup_memory_headroom(proc, root) is None
        assert _host_memory._cgroup_memory_headroom(
            str(tmp_path / 'missing'), root) is None

    def test_a_v1_memory_controller_limit_is_read(self, tmp_path):
        from uacpy.core import _host_memory
        proc, root = self._cgroup(
            tmp_path, ['4:cpu,cpuacct:/x', '3:memory:/job'], {
                'memory/job/memory.limit_in_bytes': '2048',
                'memory/job/memory.usage_in_bytes': '48'})
        assert _host_memory._cgroup_memory_headroom(proc, root) == 2000
        proc, root = self._cgroup(tmp_path, ['3:memory:/job'], {
            'memory/job/memory.limit_in_bytes': str(1 << 62),
            'memory/job/memory.usage_in_bytes': '48'})
        assert _host_memory._cgroup_memory_headroom(proc, root) is None
