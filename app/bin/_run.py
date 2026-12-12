"""Entry point of the ``gws`` command, invoked by ``bin/gws``.

If started as root, creates the ``GWS_UID``/``GWS_GID`` user (default 1000/1000), prepares the directories
and re-runs itself as that user. On the server start, also hands the var and temporary directories
and the stdout/stderr pipes over to the user (NGINX reopens them as ``/dev/stdout``).
Otherwise (e.g. ``docker run -u``), runs as the current user and sets ``GWS_UID``/``GWS_GID`` to its ids.

As the run user, sets up the CA bundle, then runs the GWS command line (``_gws_cli.py``)
or, with ``-p <script> <args>``, a Python script.

Only the standard library is used here.
"""

import grp
import os
import pwd
import shutil
import subprocess
import sys

APP_DIR = os.getenv('GWS_APP_DIR') or '/gws-app'
VAR_DIR = os.getenv('GWS_VAR_DIR') or '/gws-var'
TMP_DIR = os.getenv('GWS_TMP_DIR') or '/tmp/gws'
TMP_HOME_DIR = f'{TMP_DIR}/home'

DEFAULT_UID = 1000
DEFAULT_GID = 1000
DEFAULT_USER_NAME = 'gws'

GWS_CLI = f'{APP_DIR}/bin/_gws_cli.py'

SYSTEM_CA_BUNDLE = '/etc/ssl/certs/ca-certificates.crt'
CA_BUNDLE = f'{VAR_DIR}/config/ca-bundle.crt'
CA_BUNDLE_VARS = ['SSL_CERT_FILE', 'CURL_CA_BUNDLE', 'LDAPTLS_CACERT']


def main():
    args = sys.argv[1:]
    is_server_start = args[:2] == ['server', 'start']
    python = sys.executable

    if os.getuid() == 0:
        handle_root(is_server_start)
        os.execv(python, [python, os.path.abspath(__file__), *args])

    # from here on, running as GWS_UID (if started as root) or as the user set with docker run -u

    uid = os.getuid()
    gid = os.getgid()

    os.environ['GWS_UID'] = str(uid)
    os.environ['GWS_GID'] = str(gid)

    os.makedirs(TMP_DIR, exist_ok=True)
    if is_server_start:
        empty_dir(TMP_DIR)

    ensure_home_dir(uid, gid)

    extra_path = os.getenv('GWS_EXTRA_CA_BUNDLE')
    if extra_path:
        setup_ca_bundle(extra_path)

    if not args:
        args = [GWS_CLI]
    elif args[0] == '-p':
        if len(args) < 2:
            sys.exit('usage: gws -p <script> <args>')
        args = args[1:]
    else:
        args = [GWS_CLI, *args]

    os.execv(python, [python, *args])


def handle_root(is_server_start):
    uid = int(os.getenv('GWS_UID') or DEFAULT_UID)
    gid = int(os.getenv('GWS_GID') or DEFAULT_GID)

    # create the gws user and group if they don't exist
    try:
        grp.getgrgid(gid)
    except KeyError:
        subprocess.run(['groupadd', '-g', str(gid), DEFAULT_USER_NAME], check=True)
    try:
        pwd.getpwuid(uid)
    except KeyError:
        subprocess.run(['useradd', '-u', str(uid), '-g', str(gid), DEFAULT_USER_NAME], check=True)

    ensure_home_dir(uid, gid)

    ensure_dir(TMP_DIR, uid, gid, 0o1777)
    ensure_dir(VAR_DIR, uid, gid, 0o750)

    # leftovers from a previous run may belong to another user
    if is_server_start:
        subprocess.run(['chown', '-R', f'{uid}:{gid}', VAR_DIR, TMP_DIR], check=True)
        for fd in [1, 2]:
            os.fchown(fd, uid, gid)

    # drop root privileges
    os.setgroups([])
    os.setgid(gid)
    os.setuid(uid)


def setup_ca_bundle(extra_path):
    try:
        with open(SYSTEM_CA_BUNDLE, 'rb') as fp:
            system_certs = fp.read()
        with open(extra_path, 'rb') as fp:
            extra_certs = fp.read()
    except OSError as exc:
        sys.exit(f'GWS_EXTRA_CA_BUNDLE: cannot read {extra_path}: {exc}')

    os.makedirs(os.path.dirname(CA_BUNDLE), exist_ok=True)
    tmp_path = f'{CA_BUNDLE}.{os.getpid()}'
    with open(tmp_path, 'wb') as fp:
        fp.write(system_certs + b'\n' + extra_certs)
    os.replace(tmp_path, CA_BUNDLE)

    for name in CA_BUNDLE_VARS:
        os.environ[name] = CA_BUNDLE


def ensure_home_dir(uid, gid):
    # with docker run -u, the uid may have no passwd entry,
    # or a home directory the user cannot create or own
    try:
        home_dir = pwd.getpwuid(uid).pw_dir
        ensure_dir(home_dir, uid, gid, 0o750)
    except (KeyError, OSError):
        home_dir = TMP_HOME_DIR
        ensure_dir(home_dir, uid, gid, 0o750)
    os.environ['HOME'] = home_dir


def ensure_dir(path, uid, gid, mode):
    os.makedirs(path, exist_ok=True)
    os.chown(path, uid, gid)
    os.chmod(path, mode)


def empty_dir(path):
    for name in os.listdir(path):
        p = os.path.join(path, name)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
        else:
            os.unlink(p)


if __name__ == '__main__':
    main()
